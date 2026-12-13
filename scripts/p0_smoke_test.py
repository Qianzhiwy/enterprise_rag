"""
P0 冒烟测试：验证模型接入层与观测审计层的关键能力。

覆盖 4 个场景：
    1. 正常调用         —— 走 main/fast profile，产出 token 计量与审计
    2. 结构化输出        —— pydantic schema 解析，parsed 可用
    3. 上游不可达        —— 错误被分类为 connection/timeout，按配置重试后抛出
    4. 主模型失败降级    —— fallback profile 接管，结果标记 degraded=True

另附：trace_id 串联检查、指标快照、审计文件条数变化。

运行：python scripts/p0_smoke_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel

from llm.errors import LLMError
from llm.gateway import LLMGateway, get_gateway
from llm.registry import ModelProfile, ModelRegistry, build_default_registry
from observability.logging import bind_context, get_logger, new_trace_id
from observability.metrics import DEFAULT_METRICS

logger = get_logger("smoke")
AUDIT_FILE = Path(__file__).resolve().parents[1] / "logs" / "audit.jsonl"


class Echo(BaseModel):
    """结构化输出测试用的最小 schema。"""

    answer: str


def case_normal(gateway: LLMGateway) -> None:
    print("\n[1] 正常调用")
    with bind_context(trace_id="smoke-normal", tenant_id="demo", user_id="u-normal"):
        result = gateway.chat("用一句话解释什么是 RAG。", profile="fast")
    print(f"    profile={result.profile} model={result.model}")
    print(
        f"    tokens_in={result.tokens_in} tokens_out={result.tokens_out} "
        f"cost={result.cost_usd} latency={result.latency_ms}ms attempts={result.attempts}"
    )
    print(f"    回答：{result.content[:60]}")


def case_structured(gateway: LLMGateway) -> None:
    print("\n[2] 结构化输出")
    with bind_context(
        trace_id="smoke-structured", tenant_id="demo", user_id="u-structured"
    ):
        result = gateway.chat(
            "把 RAG 的含义用一句中文说明，answer 字段填写。",
            profile="fast",
            structured=Echo,
        )
    print(f"    parsed={result.parsed!r} tokens={result.tokens_in}/{result.tokens_out}")


def case_unreachable() -> None:
    """上游地址故意写错，且不配 fallback：应当重试后抛出明确的错误码。"""
    print("\n[3] 上游不可达（重试后抛错）")
    broken = ModelProfile(
        name="broken",
        model="qwen-plus",
        api_key="sk-not-a-real-key",
        base_url="http://127.0.0.1:9/v1",
        timeout=2,
        max_retries=2,
        backoff_base=0.1,
        fallback=None,
    )
    gateway = LLMGateway(registry=ModelRegistry({"broken": broken}))
    with bind_context(
        trace_id="smoke-unreachable", tenant_id="demo", user_id="u-unreachable"
    ):
        try:
            gateway.chat("hi", profile="broken")
            print("    ✗ 预期失败但成功了")
        except LLMError as exc:
            print(
                f"    ✓ 捕获 {type(exc).__name__}: code={exc.code.value} "
                f"attempts={exc.attempts} retryable={exc.retryable}"
            )


def case_fallback() -> None:
    """上游不可达 + 配置 fallback：应当由真实主模型接管，degraded=True。"""
    print("\n[4] 主模型失败 → 兜底降级")
    real = build_default_registry().get("fast")
    broken = ModelProfile(
        name="broken",
        model="qwen3.7-flash",
        api_key="sk-ws-H.EILDXYX.Aat1.MEUCIG-EhzgoD0q34h93CuxnJrNgowY0maLQsAABZufX0h2RAiEA-qsC2wZbM68Jxzq5Q8z1kUxX8uGgSZLPKcV3F06tTtI",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        timeout=2,
        max_retries=1,
        backoff_base=0.1,
        fallback="fast",
    )
    registry = ModelRegistry({"broken": broken, "fast": real})
    gateway = LLMGateway(registry=registry)
    with bind_context(
        trace_id="smoke-fallback", tenant_id="demo", user_id="u-fallback"
    ):
        result = gateway.chat("回复两个字：你好。", profile="broken")
    print(
        f"    实际服务 profile={result.profile} degraded={result.degraded} "
        f"attempts={result.attempts}"
    )
    print(f"    回答：{result.content[:40]}")


def audit_line_count() -> int:
    if not AUDIT_FILE.exists():
        return 0
    return sum(1 for _ in AUDIT_FILE.open(encoding="utf-8"))


def main() -> None:
    before = audit_line_count()
    gateway = get_gateway()

    scenarios = [
        ("1 正常调用", lambda: case_normal(gateway)),
        ("2 结构化输出", lambda: case_structured(gateway)),
        ("3 上游不可达", case_unreachable),
        ("4 降级兜底", case_fallback),
    ]

    for name, scenario in scenarios:
        try:
            scenario()
        except Exception as exc:  # 单个场景失败不阻断其余场景
            print(f"    ✗ 场景失败：{name} -> {type(exc).__name__}: {exc}")

    # ------------------------ 汇总 ------------------------
    print("\n[5] 指标快照")
    for key, stats in DEFAULT_METRICS.snapshot().items():
        print(f"    {key}: {stats}")

    after = audit_line_count()
    print(f"\n[6] 审计：{AUDIT_FILE}")
    print(f"    本次新增 {after - before} 条事件，累计 {after} 条")

    print(
        "\n[7] trace_id 检查（应为 smoke-normal / smoke-structured / "
        "smoke-unreachable / smoke-fallback 四条链路）"
    )
    if AUDIT_FILE.exists():
        for line in AUDIT_FILE.read_text(encoding="utf-8").splitlines()[-6:]:
            import json

            event = json.loads(line)
            print(
                f"    {event['trace_id']:18} {event['kind']:11} "
                f"{event['name']:8} {event['status']:9} "
                f"{event['latency_ms']}ms"
            )


if __name__ == "__main__":
    main()
