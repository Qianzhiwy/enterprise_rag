"""Step 4.1 验收：写工具必须先审批，拒绝时零副作用。"""

import uuid
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from graph.state import GraphState
from graph.workflow import create_workflow

TICKET_PATH = Path(__file__).resolve().parent.parent / "logs" / "tickets.jsonl"
QUESTION = "帮我把这个问题登记成工单：A350 商务舱的座位数在知识库里查不到，需要人工跟进"


def ticket_count() -> int:
    if not TICKET_PATH.exists():
        return 0
    with TICKET_PATH.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def start(flow, question: str) -> tuple[dict[str, Any], RunnableConfig]:
    thread_id = f"s41-{uuid.uuid4().hex[:6]}"
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 40,
    }
    payload = cast(
        GraphState,
        {
            "messages": [HumanMessage(content=question)],
            "user_id": "u-step4",
            "trace_id": f"step4-{thread_id}",
            "tenant_id": "demo",
        },
    )
    return flow.invoke(payload, config=config), config


def tools_of(result: dict[str, Any]) -> list[str]:
    return [entry["name"] for entry in result.get("tool_audit") or []]


flow = create_workflow()
base_count = ticket_count()
print(f"起始工单数：{base_count}")

# ---------------- 场景 A：拒绝 ----------------
print("\n=== A. 拒绝审批 ===")
out, cfg = start(flow, QUESTION)

assert "__interrupt__" in out, (
    "没有触发审批：模型可能没调用 create_ticket。" f"实际工具调用：{tools_of(out)}"
)

payload = out["__interrupt__"][0].value
print(f"  中断类型 : {payload.get('type')}")
for item in payload.get("requests") or []:
    print(f"  待审批   : {item['tool']} risk={item['risk']} args={item['args']}")
title = str(payload["requests"][0]["args"].get("title") or "")
assert "A350" in title, f"工单标题应反映用户报告的问题，实际：{title}"
out = flow.invoke(
    Command(resume={"approved": False, "reason": "验收：用户取消"}), config=cfg
)

forbidden = [e for e in out.get("tool_audit") or [] if e["status"] == "forbidden"]
print(
    f"  拒绝后工具: {[(e['name'], e['status']) for e in out.get('tool_audit') or []]}"
)
print(f"  回答      : {str(out.get('answer'))[:120]}")
print(f"  工单数    : {ticket_count()}（应为 {base_count}）")

assert forbidden, "拒绝后应有 forbidden 记录"
assert ticket_count() == base_count, "拒绝后不应产生工单"

# ---------------- 场景 B：批准 ----------------
print("\n=== B. 批准审批 ===")
out, cfg = start(flow, QUESTION)

assert "__interrupt__" in out, "第二次也没触发审批"
out = flow.invoke(
    Command(resume={"approved": True, "reason": "验收：确认登记"}), config=cfg
)

done = [
    e
    for e in out.get("tool_audit") or []
    if e["name"] == "create_ticket" and e["status"] == "ok"
]
print(
    f"  工具记录  : {[(e['name'], e['status']) for e in out.get('tool_audit') or []]}"
)
print(f"  回答      : {str(out.get('answer'))[:120]}")
print(f"  工单数    : {ticket_count()}（应为 {base_count + 1}）")

assert done, "批准后应有成功的 create_ticket 记录"
assert ticket_count() == base_count + 1, "批准后应新增一条工单"

print("\nStep 4.1 通过：拒绝零副作用 / 批准才执行")
