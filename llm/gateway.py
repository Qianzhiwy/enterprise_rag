"""
统一模型接入网关（LLM Gateway）。

一次 invoke 内部的固定编排：

    profile 解析 → 熔断检查 → 调用（带超时）
        └ 失败 → 分类错误码
              ├ 可重试（超时/限流/连接/5xx）→ 指数退避重试
              └ 不可重试（401/400）→ 直接降级
        └ 重试用尽 → 降级到 fallback profile
    成功 / 最终失败 → 计量 token → 记指标 → 写审计 → 返回

业务侧只写 gateway.chat(..., profile="main")，
超时、重试、熔断、降级、审计都在这一层完成，改策略不用碰业务代码。
"""

import os
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage, convert_to_messages

from llm.cost import estimate_cost, extract_tokens
from llm.errors import LLMError, LLMErrorCode, classify_exception
from llm.registry import ModelProfile, ModelRegistry, build_default_registry
from observability.audit import DEFAULT_AUDIT, redact
from observability.logging import get_logger
from observability.metrics import DEFAULT_METRICS

logger = get_logger("llm")

CIRCUIT_THRESHOLD = int(os.getenv("LLM_CIRCUIT_THRESHOLD", "5"))
CIRCUIT_COOLDOWN = float(os.getenv("LLM_CIRCUIT_COOLDOWN", "30"))


@dataclass
class LLMResult:
    """一次网关调用的完整结果，调用方需要的信息都在这里。"""

    content: str
    profile: str  # 最终真正提供服务的 profile
    model: str
    parsed: Any = None  # structured 模式下的 pydantic 对象
    message: Any = None  # 原始 AIMessage，需要继续交给 LangGraph 时用
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    attempts: int = 1
    degraded: bool = False  # True 表示主模型失败、由兜底模型接管
    tags: dict[str, Any] = field(default_factory=dict)


def _preview(messages: Sequence[BaseMessage], limit: int = 400) -> str:
    parts = []
    for message in messages:
        role = getattr(message, "type", "user")
        parts.append(f"[{role}] {message.content}")
    return redact("\n".join(parts), limit)


def _thinking_enabled() -> bool:
    """Qwen3 系列的思考模式。默认关闭：延迟高一个数量级，收益不明显。"""
    return os.getenv("LLM_ENABLE_THINKING", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class LLMGateway:
    def __init__(
        self,
        registry: ModelRegistry | None = None,
        audit: Any = None,
        metrics: Any = None,
    ) -> None:
        self.registry = registry or build_default_registry()
        self.audit = audit or DEFAULT_AUDIT
        self.metrics = metrics or DEFAULT_METRICS

        # (profile 名, schema) → 已构建的模型实例，避免每次调用都重建客户端
        self._models: dict[tuple[str, Any, Any], Any] = {}
        # 熔断状态：profile 名 → [连续失败次数, 熔断恢复时间戳]
        self._breaker: dict[str, list[float]] = {}

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: str | Sequence[BaseMessage] | Sequence[dict],
        *,
        profile: str = "main",
        structured: Any = None,
        tools: Sequence[Any] | None = None,
        tags: dict[str, Any] | None = None,
    ) -> LLMResult:
        """
        统一调用入口。

        参数：
            messages：字符串、LangChain Message 列表、或 dict 列表
            profile：用途（main / fast / fallback）
            structured：传 pydantic 模型类时启用结构化输出，结果在 result.parsed
            tools：传工具列表时启用 tool calling，结果在 result.message.tool_calls
                   （与 structured 互斥）
        """

        if structured is not None and tools:
            raise ValueError(
                "structured 与 tools 不能同时使用："
                "结构化输出会让模型强制返回固定 schema，二者语义冲突"
            )

        normalized = self._normalize_messages(messages)
        primary = self.registry.get(profile)
        tags = dict(tags or {})

        # 熔断：主 profile 连续失败太多次，直接走兜底，不再白白等超时
        if self._breaker_open(primary.name) and primary.fallback:
            logger.warning(
                "主模型处于熔断状态，直接降级",
                extra={"profile": primary.name, "fallback": primary.fallback},
            )
            fallback = self.registry.get(primary.fallback)
            return self._call(
                fallback, normalized, structured, tools=tools, degraded=True, tags=tags
            )

        try:
            return self._call(
                primary, normalized, structured, tools=tools, degraded=False, tags=tags
            )
        except LLMError as primary_error:
            if not primary.fallback:
                raise

            # 主模型彻底失败 → 换兜底模型再试一次（跨模型降级）
            logger.warning(
                "主模型调用失败，降级到兜底模型",
                extra={
                    "profile": primary.name,
                    "fallback": primary.fallback,
                    "error_code": primary_error.code.value,
                },
            )
            fallback = self.registry.get(primary.fallback)
            try:
                return self._call(
                    fallback,
                    normalized,
                    structured,
                    tools=tools,
                    degraded=True,
                    tags=tags,
                )
            except LLMError as fallback_error:
                raise LLMError(
                    LLMErrorCode.RETRIES_EXHAUSTED,
                    f"主模型与兜底模型均失败：{primary_error} / {fallback_error}",
                    profile=fallback.name,
                    model=fallback.model,
                    attempts=primary_error.attempts + fallback_error.attempts,
                ) from fallback_error

    # 语义化别名，读代码更顺
    invoke = chat

    def model(self, profile: str = "main", structured: Any = None) -> Any:
        """
        取出底层 LangChain 模型实例，给 create_agent 这类需要模型对象的框架用。

        注意：从这里取出的模型绕过了网关的重试/降级/审计。
        仅用于框架内部必须传模型对象的场景，业务调用请走 chat()。
        """
        return self._build_model(self.registry.get(profile), structured)

    def health(self) -> dict:
        """给 /health 用的自检信息。"""
        return {
            "profiles": {
                name: self.registry.get(name).model for name in self.registry.names()
            },
            "breaker": {
                name: {"failures": int(state[0]), "open": self._breaker_open(name)}
                for name, state in self._breaker.items()
            },
            "metrics": self.metrics.snapshot(),
        }

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------

    def _normalize_messages(self, messages: Any) -> list[BaseMessage]:
        if isinstance(messages, str):
            return [HumanMessage(content=messages)]
        if isinstance(messages, BaseMessage):
            return [messages]
        # ChatPromptValue 等 PromptValue 支持 to_messages()
        if hasattr(messages, "to_messages"):
            return list(messages.to_messages())
        if isinstance(messages, (list, tuple)):
            return list(convert_to_messages(list(messages)))
        raise TypeError(f"不支持的消息类型：{type(messages)!r}")

    @staticmethod
    def _tool_key(tools: Sequence[Any] | None) -> tuple[str, ...] | None:
        """把工具集压成稳定的缓存键：按名字排序，与列表顺序无关。

        不能用 id(tools)：调用方每次从注册表新建一个 list，id 每次都变，
        缓存会永远不命中，等于每次调用都重建客户端。
        """
        if not tools:
            return None

        names = (
            getattr(t, "name", None) or getattr(t, "tool_name", None) or repr(t)
            for t in tools
        )
        return tuple(sorted(names))

    def _build_model(
        self,
        profile: ModelProfile,
        structured: Any = None,
        tools: Sequence[Any] | None = None,
    ) -> Any:

        tool_key = self._tool_key(tools)
        key = (profile.name, id(structured) if structured else None, tool_key)

        cached = self._models.get(key)
        if cached is not None:
            return cached

        model = init_chat_model(
            model=profile.model,
            model_provider="openai",
            api_key=profile.api_key,
            base_url=profile.base_url,
            temperature=profile.temperature,
            timeout=profile.timeout,
            # 关掉 SDK 自带的重试，统一由网关控制：否则「重试了几次」不可观测
            max_retries=0,
            extra_body=None if _thinking_enabled() else {"enable_thinking": False},
        )

        if structured is not None:
            # include_raw=True：既能拿到解析后的对象，也能拿到原始 message 统计 token
            model = model.with_structured_output(structured, include_raw=True)
        elif tools:
            # bind_tools()：既能拿到解析后的对象，也能拿到原始 message 统计 token
            model = model.bind_tools(list(tools))

        self._models[key] = model
        return model

    def _breaker_open(self, profile_name: str) -> bool:
        state = self._breaker.get(profile_name)
        if not state:
            return False
        return state[0] >= CIRCUIT_THRESHOLD and time.time() < state[1]

    def _record_failure(self, profile_name: str) -> None:
        state = self._breaker.setdefault(profile_name, [0, 0.0])
        state[0] += 1
        if state[0] >= CIRCUIT_THRESHOLD:
            state[1] = time.time() + CIRCUIT_COOLDOWN

    def _record_success(self, profile_name: str) -> None:
        self._breaker[profile_name] = [0, 0.0]

    def _call(
        self,
        profile: ModelProfile,
        messages: list[BaseMessage],
        structured: Any,
        tools: Sequence[Any] | None,
        *,
        degraded: bool,
        tags: dict[str, Any],
    ) -> LLMResult:
        model = self._build_model(profile, structured, tools)
        prompt_preview = _preview(messages)
        last_error: LLMError | None = None

        for attempt in range(1, profile.max_retries + 2):
            began = time.perf_counter()
            try:
                raw = model.invoke(messages)
            except Exception as exc:
                latency_ms = int((time.perf_counter() - began) * 1000)
                code, retryable, status_code = classify_exception(exc)
                last_error = LLMError(
                    code,
                    f"{type(exc).__name__}: {exc}"[:300],
                    profile=profile.name,
                    model=profile.model,
                    retryable=retryable,
                    attempts=attempt,
                    status_code=status_code,
                )
                self._record_failure(profile.name)
                self.metrics.record(
                    f"llm:{profile.name}",
                    latency_ms=latency_ms,
                    ok=False,
                    degraded=degraded,
                )

                logger.warning(
                    "模型调用失败",
                    extra={
                        "profile": profile.name,
                        "model": profile.model,
                        "attempt": attempt,
                        "max_attempts": profile.max_retries + 1,
                        "error_code": code.value,
                        "retryable": retryable,
                        "latency_ms": latency_ms,
                        "error": last_error.message,
                    },
                )

                if retryable and attempt <= profile.max_retries:
                    # 指数退避：0.5s → 1s → 2s，避免限流时越重试越崩
                    time.sleep(profile.backoff_base * (2 ** (attempt - 1)))
                    continue

                self.audit.record_llm(
                    profile=profile.name,
                    model=profile.model,
                    status="error",
                    latency_ms=latency_ms,
                    attempts=attempt,
                    error_code=code.value,
                    prompt_preview=prompt_preview,
                    tags={"degraded": degraded, **tags},
                )
                raise last_error

            # ---------------- 成功分支 ----------------
            latency_ms = int((time.perf_counter() - began) * 1000)
            self._record_success(profile.name)

            message, parsed = self._unpack(raw, structured)

            # 结构化输出解析失败：模型没按 schema 返回，重试一次通常能好转
            if structured is not None and parsed is None:
                last_error = LLMError(
                    LLMErrorCode.OUTPUT_PARSE,
                    "结构化输出解析失败",
                    profile=profile.name,
                    model=profile.model,
                    retryable=attempt <= profile.max_retries,
                    attempts=attempt,
                )
                self.audit.record_llm(
                    profile=profile.name,
                    model=profile.model,
                    status="error",
                    latency_ms=latency_ms,
                    attempts=attempt,
                    error_code=LLMErrorCode.OUTPUT_PARSE.value,
                    prompt_preview=prompt_preview,
                    tags={"degraded": degraded, **tags},
                )
                if attempt <= profile.max_retries:
                    continue
                raise last_error

            tool_calls = getattr(message, "tool_calls", [])
            audit_tags = {"degraded": degraded, **tags}
            if tool_calls:
                # 调工具那一轮 content 是空串，不记"想调什么"，报表里就是一片空白
                audit_tags["tool_calls"] = [tc.get("name") for tc in tool_calls]
                audit_tags["tool_args"] = [tc.get("args") for tc in tool_calls]
            tokens_in, tokens_out = extract_tokens(message)
            cost = estimate_cost(tokens_in, tokens_out)
            content = str(getattr(message, "content", "") or "")

            self.metrics.record(
                f"llm:{profile.name}",
                latency_ms=latency_ms,
                ok=True,
                degraded=degraded,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost,
            )
            self.audit.record_llm(
                profile=profile.name,
                model=profile.model,
                status="degraded" if degraded else "ok",
                latency_ms=latency_ms,
                attempts=attempt,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost,
                prompt_preview=prompt_preview,
                response_preview=content,
                tags={"degraded": degraded, **tags},
            )
            logger.info(
                "模型调用完成",
                extra={
                    "profile": profile.name,
                    "model": profile.model,
                    "attempts": attempt,
                    "latency_ms": latency_ms,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "cost_usd": cost,
                    "degraded": degraded,
                },
            )

            return LLMResult(
                content=content,
                profile=profile.name,
                model=profile.model,
                parsed=parsed,
                message=message,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost,
                latency_ms=latency_ms,
                attempts=attempt,
                degraded=degraded,
                tags=tags,
            )

        # 理论不可达（循环内必 return 或 raise），兜底保证异常类型明确
        raise last_error or LLMError(
            LLMErrorCode.UPSTREAM,
            "未知调用失败",
            profile=profile.name,
            model=profile.model,
        )

    def _unpack(self, raw: Any, structured: Any) -> tuple[Any, Any]:
        """把 include_raw 的返回拆成 (message, parsed)。"""
        if structured is None:
            return raw, None
        if isinstance(raw, dict):
            return raw.get("raw"), raw.get("parsed")
        # 少数实现不带 include_raw，直接返回 pydantic 对象
        return None, raw


_gateway: LLMGateway | None = None


def get_gateway() -> LLMGateway:
    """全局单例：整个进程共用一份客户端、熔断状态和指标。"""
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway
