"""
验证图节点内的模型调用已经全部走网关，并且 trace_id 能从 State 透传到审计。

为什么单独测这两个节点：
    rewrite_query（query 改写）和 update_summary（摘要维护）只依赖 LLM，
    不需要 pgvector / Postgres checkpoint。数据库没起来时，
    也能验证「State → trace_id → 节点 → 网关 → 审计」这条链路是通的。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage

from graph.nodes import rewrite_query, update_conversation_summary
from observability.logging import trace_node


def build_long_history() -> list:
    """构造 7 轮对话（14 条消息），触发摘要节点（阈值 12 条）。"""
    history: list = []
    for turn in range(1, 8):
        history.append(HumanMessage(content=f"第 {turn} 个问题：CloudLux 有哪些机型？"))
        history.append(AIMessage(content=f"第 {turn} 次回答：CloudLux 目前有空客 A350 和波音 787。"))
    history.append(HumanMessage(content="那它的商务舱有什么配置？"))
    return history


def main() -> None:
    state = {
        "messages": build_long_history(),
        "user_id": "u-graph-demo",
        "tenant_id": "demo",
        "trace_id": "graph-demo-001",
        # 摘要相关字段：故意设为 0，让摘要节点真的执行一次
        "summary": "",
        "summary_message_count": 0,
        "long_term_memories": [],
    }

    print("[1] rewrite_query（把「它」改写成可独立检索的问题）")
    result = trace_node(rewrite_query)(state)
    print("    rewritten_query =", result["rewritten_query"])

    state["rewritten_query"] = result["rewritten_query"]

    print("\n[2] update_summary（维护对话摘要）")
    summary_result = trace_node(update_conversation_summary)(state)
    print("    summary =", summary_result["summary"][:200])

    print("\n[3] 审计里应出现两条 trace_id=graph-demo-001 的 llm_call")
    audit_file = Path(__file__).resolve().parents[1] / "logs" / "audit.jsonl"
    import json

    for line in audit_file.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["trace_id"] == "graph-demo-001":
            print(f"    {event['kind']:11} {event['name']:8} {event['status']:8} "
                  f"tokens={event['tokens_in']}/{event['tokens_out']} "
                  f"{event['latency_ms']}ms tags={event['payload'].get('stage')}")


if __name__ == "__main__":
    main()
