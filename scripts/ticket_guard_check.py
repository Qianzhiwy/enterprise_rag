"""8.4 写操作守卫验收：硬规则要拦得住，软提示不能误拦。"""

from langchain_core.messages import HumanMessage

from graph.agent_loop import guard_ticket, ticket_warning
from graph.state import GraphState
from typing import cast


def state(human: str, audits=None) -> GraphState:
    return cast(
        GraphState,
        {"messages": [HumanMessage(content=human)], "tool_audit": audits or []},
    )


HIT = [{"name": "knowledge_search", "citations": [{"index": 1}, {"index": 2}]}]
MISS = [{"name": "knowledge_search", "citations": []}]

CASES = [
    (
        "没要求建单",
        state("你好，介绍一下你自己"),
        {"title": "知识库缺失"},
        "intent_not_requested",
    ),
    (
        "声称缺失但没检索",
        state("帮我建个工单：A350 座位数查不到"),
        {"title": "A350 座位数查不到"},
        "no_retrieval_evidence",
    ),
    (
        "声称缺失但检索有结果",
        state("帮我建个工单：A350 座位数查不到", HIT),
        {"title": "A350 座位数查不到"},
        None,
    ),
    (
        "声称缺失且检索为空",
        state("帮我建个工单：A350 座位数查不到", MISS),
        {"title": "A350 座位数查不到"},
        None,
    ),
    (
        "投诉类无缺失措辞",
        state("帮我建个工单：我要投诉客服态度"),
        {"title": "投诉客服态度"},
        None,
    ),
    (
        "声称缺失却自引答案",
        state("帮我建个工单：A350 座位数查不到", HIT),
        {
            "title": "A350 座位数查不到",
            "detail": "命中 document_id=A350_Spec_pdf，座位 500-575 个",
        },
        "contradictory_claim",
    ),
]


def main() -> None:
    failed = 0

    for name, st, args, expect in CASES:
        got = guard_ticket(st, args)
        code = got.get("code") if got else None
        ok = code == expect
        print(f"[{'PASS' if ok else 'FAIL'}] {name:16} expect={expect} got={code}")
        failed += 0 if ok else 1

    # 软提示：只有"声称缺失 + 检索有结果"才出警告
    state_hit: GraphState = state("帮我建个工单：查不到", HIT)
    state_miss: GraphState = state("帮我建个工单：查不到", MISS)
    warn_hit = ticket_warning(state_hit, {"title": "查不到"})
    warn_miss = ticket_warning(state_miss, {"title": "查不到"})
    print(f"[{'PASS' if warn_hit else 'FAIL'}] 有反证时给警告")
    failed += 0 if warn_hit else 1
    print(f"[{'PASS' if not warn_miss else 'FAIL'}] 无结果时不警告")
    failed += 0 if not warn_miss else 1

    if failed:
        raise SystemExit(f"{failed} 项失败")
    print("\n全部通过")


if __name__ == "__main__":
    main()
