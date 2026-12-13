"""
模型配置注册表（Model Registry）。

核心思想：业务代码不再关心「用哪个模型、什么温度、超时多少」，
只声明用途—— main（负责最终回答）、fast（负责改写/摘要这类轻任务）。
用哪个供应商、切不切备用模型，全部收在这一层配置里。

环境变量：
    QWEN_MODEL / QWEN_FAST_MODEL / QWEN_FALLBACK_MODEL
    LLM_TIMEOUT            main 超时秒数，默认 60
    LLM_TIMEOUT_FAST       fast 超时秒数，默认 15
    LLM_MAX_RETRIES        失败重试次数，默认 2
    LLM_BACKOFF_BASE       指数退避基数秒，默认 0.5
    LLM_TEMPERATURE        默认 0.0（问答场景要确定性）
"""

import os
from dataclasses import dataclass

from llm.errors import LLMError, LLMErrorCode


@dataclass(frozen=True)
class ModelProfile:
    """一个「用途 → 模型参数」的具名配置。"""

    name: str
    model: str
    api_key: str
    base_url: str | None = None
    temperature: float = 0.0
    timeout: float = 60.0
    max_retries: int = 2
    backoff_base: float = 0.5
    fallback: str | None = None      # 降级目标 profile 名


class ModelRegistry:
    def __init__(self, profiles: dict[str, ModelProfile]) -> None:
        self._profiles = profiles

    def get(self, name: str) -> ModelProfile:
        profile = self._profiles.get(name)
        if profile is None:
            raise LLMError(
                LLMErrorCode.NOT_CONFIGURED,
                f"模型 profile 未配置：{name}，已配置：{sorted(self._profiles)}",
                profile=name,
            )
        return profile

    def names(self) -> list[str]:
        return sorted(self._profiles)

    def __contains__(self, name: object) -> bool:
        return name in self._profiles


def build_default_registry() -> ModelRegistry:
    from config import QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL

    assert QWEN_MODEL is not None, "QWEN_MODEL 未配置"
    assert QWEN_API_KEY is not None, "QWEN_API_KEY 未配置"

    timeout_main = float(os.getenv("LLM_TIMEOUT", "60"))
    timeout_fast = float(os.getenv("LLM_TIMEOUT_FAST", "15"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
    backoff_base = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))

    fast_model = os.getenv("QWEN_FAST_MODEL") or QWEN_MODEL
    fallback_model = os.getenv("QWEN_FALLBACK_MODEL")

    profiles: dict[str, ModelProfile] = {
        # 主模型：回答用户问题
        "main": ModelProfile(
            name="main",
            model=QWEN_MODEL,
            api_key=QWEN_API_KEY,
            base_url=QWEN_BASE_URL,
            temperature=temperature,
            timeout=timeout_main,
            max_retries=max_retries,
            backoff_base=backoff_base,
            fallback="fallback" if fallback_model else None,
        ),
        # 轻任务：query 改写、记忆抽取、摘要。独立 profile 便于单独限流/降级
        "fast": ModelProfile(
            name="fast",
            model=fast_model,
            api_key=QWEN_API_KEY,
            base_url=QWEN_BASE_URL,
            temperature=temperature,
            timeout=timeout_fast,
            max_retries=max_retries,
            backoff_base=backoff_base,
            fallback="fallback" if fallback_model else "main",
        ),
    }

    if fallback_model:
        # 兜底模型：主模型故障时接管。可以不配，配了才有真正的跨模型降级
        profiles["fallback"] = ModelProfile(
            name="fallback",
            model=fallback_model,
            api_key=os.getenv("QWEN_FALLBACK_API_KEY") or QWEN_API_KEY,
            base_url=os.getenv("QWEN_FALLBACK_BASE_URL") or QWEN_BASE_URL,
            temperature=temperature,
            timeout=timeout_main,
            max_retries=max_retries,
            backoff_base=backoff_base,
            fallback=None,
        )

    return ModelRegistry(profiles)
