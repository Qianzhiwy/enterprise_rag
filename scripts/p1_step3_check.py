"""Step 3 验收：注册表、4 个新工具、循环能串多工具。"""

import json
import uuid
from typing import Any, cast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from graph.state import GraphState
from graph.workflow import create_workflow
from ingestion.chunk_store import load_chunks
from tools import get_registry

registry = get_registry()

print("=== 1. 注册表 ===")
for spec in registry.specs():
    print(
        f"  {spec.name:<18} risk={spec.risk.value:<5} "
        f"approval={str(spec.requires_approval):<5} "
        f"timeout={spec.timeout_s}s max_out={spec.max_output_chars}"
    )
assert len(registry) == 5, f"期望 5 个工具，实际 {len(registry)}"

print("\n=== 2. 工具单测 ===")

print("  get_current_time :", registry.get("get_current_time").tool.invoke({}))

good = registry.get("calculator").tool.invoke({"expression": "(1200 - 350) * 0.8"})
print("  calculator 正常  :", good)
assert good["status"] == "ok" and abs(good["result"] - 680) < 1e-9

evil = registry.get("calculator").tool.invoke(
    {"expression": "__import__('os').system('echo hacked')"}
)
print("  calculator 恶意  :", evil)
assert evil["status"] == "error", "安全白名单没挡住"

doc_id = load_chunks()[0].metadata["document_id"]
doc = registry.get("get_document").tool.invoke(
    {"document_id": doc_id, "max_chars": 300}
)
print(
    f"  get_document     : status={doc['status']} file={doc['file_name']} chars={len(doc['content'])}"
)
assert doc["status"] == "ok"

missing = registry.get("get_document").tool.invoke({"document_id": "不存在的ID"})
print("  get_document 404 :", missing["status"])
assert missing["status"] == "not_found"

t1 = registry.get("create_ticket").tool.invoke(
    {"title": "Step3 验收工单", "detail": "自动测试", "priority": "low"}
)
t2 = registry.get("create_ticket").tool.invoke(
    {"title": "Step3 验收工单", "detail": "自动测试", "priority": "low"}
)
print(f"  create_ticket    : {t1['ticket_id']} duplicate={t1['duplicate']}")
print(f"  create_ticket 重试: {t2['ticket_id']} duplicate={t2['duplicate']}")
assert t2["duplicate"] is True and t2["ticket_id"] == t1["ticket_id"], "幂等没生效"

print("\n=== 3. 图里跑多工具 ===")

flow = create_workflow()
thread_id = f"step3-{uuid.uuid4().hex[:8]}"
config: RunnableConfig = {
    "configurable": {"thread_id": thread_id},
    "recursion_limit": 40,
}

questions = [
    "CloudWay 的空客A350商务舱有多少个座位？",
    "如果 200 人每人票价 1200 元打 8 折，总共多少钱？",
    "那如果改成 150 人呢？",
]

for index, question in enumerate(questions, 1):
    payload = cast(
        GraphState,
        {
            "messages": [HumanMessage(content=question)],
            "user_id": "u-step3",
            "trace_id": f"step3-{index}",
            "tenant_id": "demo",
        },
    )
    result: dict[str, Any] = flow.invoke(payload, config=config)

    tools_used = [entry["name"] for entry in result.get("tool_audit") or []]
    print(f"\n  第 {index} 轮：{question}")
    print(f"    调用工具 : {tools_used or '（无）'}")
    print(f"    step     : {result.get('step_count')}")
    print(f"    citations: {len(result.get('citations') or [])}")
    print(f"    回答     : {str(result.get('answer'))[:100]}")

print("\nStep 3 通过")
