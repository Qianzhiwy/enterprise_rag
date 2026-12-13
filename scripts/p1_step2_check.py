"""Step 2 验收：显式循环能跑通、历史干净、多轮不退化。"""

import uuid
from typing import Any, cast

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph.state import GraphState
from graph.workflow import create_workflow

flow = create_workflow()
thread_id = f"step2-{uuid.uuid4().hex[:8]}"

# 加类型标注：字面量按 RunnableConfig 做上下文推断，检查器就认了
config: RunnableConfig = {
    "configurable": {"thread_id": thread_id},
    # 节点数 = 4(前缀) + 1(build_context) + 1(agent) + 2*max_steps + 1(finalize)
    "recursion_limit": 40,
}

turns = [
    "CloudWay 航空公司的空客A350商务舱有多少个座位？",
    "那波音787的商务舱呢？",
]

for index, question in enumerate(turns, 1):
    # cast 告诉检查器"我知道这是部分状态，图里会被补齐"
    payload = cast(
        GraphState,
        {
            "messages": [HumanMessage(content=question)],
            "user_id": "u-step2",
            "trace_id": f"step2-{thread_id}-{index}",
            "tenant_id": "demo",
        },
    )

    result: dict[str, Any] = flow.invoke(payload, config=config)

    messages = result["messages"]
    system_count = sum(1 for m in messages if isinstance(m, SystemMessage))
    ai_count = sum(1 for m in messages if isinstance(m, AIMessage))
    tool_count = sum(1 for m in messages if getattr(m, "type", "") == "tool")

    print(f"\n===== 第 {index} 轮 =====")
    print(f"问题      : {question}")
    print(f"回答      : {str(result.get('answer'))[:80]}")
    print(f"citations : {len(result.get('citations') or [])}")
    print(f"step_count: {result.get('step_count')}")
    print(
        f"消息统计  : 共 {len(messages)} 条 | "
        f"System {system_count} | AI {ai_count} | Tool {tool_count}"
    )

    assert system_count == 0, "历史里出现 SystemMessage：记忆块被写回状态了"
    assert result.get("answer"), "没有产出答案"
    assert int(result.get("step_count") or 0) <= 6, "step_count 没有按轮重置"

print("\nStep 2 通过：无 SystemMessage 落库 / 有答案 / 计数按轮重置")
