"""单题复现：把一道题的每一步工具调用摊开。

为什么单独写：eval_run 跑 32 题要 8 分钟，定位一道题不该等那么久。
"""

import argparse
import json
import uuid
from typing import Any, cast

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from graph.state import GraphState
from graph.workflow import create_workflow


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--show", type=int, default=200, help="工具结果打印前 N 字")
    opts = parser.parse_args()

    flow = create_workflow()
    trace_id = f"repro-{uuid.uuid4().hex[:6]}"
    config = {
        "configurable": {"thread_id": f"repro-{uuid.uuid4().hex[:8]}"},
        "recursion_limit": 40,
    }
    payload = cast(
        GraphState,
        {
            "messages": [HumanMessage(content=opts.question)],
            "user_id": "u-repro",
            "tenant_id": "repro",
            "trace_id": trace_id,
            "node_seq": 0,
        },
    )

    print(f"trace_id = {trace_id}\n")
    out: dict[str, Any] = flow.invoke(payload, config=config)  # type: ignore
    if "__interrupt__" in out:
        out = flow.invoke(
            Command(resume={"approved": False, "reason": "复现脚本自动拒绝"}),
            config=config,  # type: ignore
        )

    names: dict[str, str] = {}
    for message in out.get("messages") or []:
        if isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                names[str(call.get("id"))] = str(call.get("name"))
                print(
                    f"[agent] → {call.get('name')}  {json.dumps(call.get('args'), ensure_ascii=False)}"
                )
        elif isinstance(message, ToolMessage):
            body = str(message.content or "").replace("\n", " ")
            name = names.get(str(message.tool_call_id), "?")
            print(f"[tool ] ← {name}  {len(body)} 字  {body[:opts.show]}")
        elif isinstance(message, AIMessage):
            text = str(message.content or "").strip()
            if text:
                print(f"[final] {text[:800]}")

    print(
        f"\nstep={out.get('step_count')} tokens={out.get('tokens_used')} "
        f"citations={len(out.get('citations') or [])}"
    )


if __name__ == "__main__":
    main()
