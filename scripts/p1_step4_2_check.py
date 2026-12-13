"""Step 4.2 验收：三闸预算 + 降级原因可区分。"""

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Any, cast

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

import graph.agent_loop as loop
from graph.state import GraphState
from graph.workflow import create_workflow

# ---------------- 1. 纯函数：三个维度分别判定 ----------------
print("=== 1. budget_exceeded 单测 ===")

cases = [
    ({"step_count": 0, "tokens_used": 0, "elapsed_ms": 0}, None),
    ({"step_count": loop.AGENT_MAX_STEPS}, "max_steps"),
    ({"tokens_used": loop.AGENT_TOKEN_BUDGET}, "token_budget"),
    ({"elapsed_ms": loop.AGENT_TIME_BUDGET_MS}, "time_budget"),
]
for state, expected in cases:
    got = loop.budget_exceeded(cast(GraphState, state))
    print(f"  {state} -> {got}")
    assert got == expected, f"期望 {expected}，实际 {got}"

# 优先级：三个都超时应该报步数
both = loop.budget_exceeded(
    cast(
        GraphState,
        {
            "step_count": loop.AGENT_MAX_STEPS,
            "tokens_used": loop.AGENT_TOKEN_BUDGET,
            "elapsed_ms": loop.AGENT_TIME_BUDGET_MS,
        },
    )
)
print(f"  三个都超 -> {both}")
assert both == "max_steps", "判定顺序应为 步数 > token > 耗时"

# ---------------- 2. 集成：把 token 预算压到 1，强制降级 ----------------
print("\n=== 2. token 预算耗尽时降级 ===")

flow = create_workflow()
thread_id = f"s42-{uuid.uuid4().hex[:6]}"
config: RunnableConfig = {
    "configurable": {"thread_id": thread_id},
    "recursion_limit": 40,
}

original_budget = loop.AGENT_TOKEN_BUDGET
loop.AGENT_TOKEN_BUDGET = 1  # 第一次 agent 调用后就必然超限

try:
    payload = cast(
        GraphState,
        {
            "messages": [
                HumanMessage(content="CloudWay 的空客A350商务舱有多少个座位？")
            ],
            "user_id": "u-step4",
            "trace_id": f"step4b-{thread_id}",
            "tenant_id": "demo",
        },
    )

    result: dict[str, Any] = flow.invoke(payload, config=config)
finally:
    loop.AGENT_TOKEN_BUDGET = original_budget

print(f"  回答     : {str(result.get('answer'))[:80]}")
print(f"  tokens   : {result.get('tokens_used')}")
print(f"  step     : {result.get('step_count')}")
print(f"  citations: {len(result.get('citations') or [])}")

assert result.get("tokens_used"), "没有累计 token，agent_node 记账缺失"
assert "上下文" in str(result.get("answer")), "降级话术不是 token 预算那一条"
assert int(result.get("step_count") or 0) <= 1, "超限后不应该继续跑工具"


def ask(q: str) -> str:
    return q.strip()[:20]


print("\nStep 4.2 通过：三维预算 + 降级原因可区分")
