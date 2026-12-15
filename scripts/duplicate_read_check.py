"""A 项验收：已返回全文的文档不再重复执行。"""

import json
from typing import cast

from langchain_core.messages import HumanMessage, ToolMessage

from graph.agent_loop import _served_full_document
from graph.state import GraphState


def doc_msg(document_id: str, truncated: bool, status: str = "ok") -> ToolMessage:
    return ToolMessage(
        content=json.dumps(
            {"status": status, "document_id": document_id, "truncated": truncated},
            ensure_ascii=False,
        ),
        tool_call_id="x",
        name="get_document",
    )


def state(*messages) -> dict:
    return {"messages": [HumanMessage(content="q"), *messages]}


CASES = [
    ("已读全文再读", state(doc_msg("d1", False)), "d1", True),
    ("上次被截断", state(doc_msg("d1", True)), "d1", False),
    ("读的是别的文档", state(doc_msg("d1", False)), "d2", False),
    ("从没读过", state(), "d1", False),
    ("空 document_id", state(doc_msg("d1", False)), "", False),
    (
        "上次读满上限",
        state(
            ToolMessage(
                content=json.dumps(
                    {
                        "status": "ok",
                        "document_id": "d1",
                        "truncated": True,
                        "max_chars": 12000,
                    }
                ),
                tool_call_id="y",
                name="get_document",
            )
        ),
        "d1",
        True,
    ),
]


def main() -> None:
    failed = 0
    for name, st, doc_id, expect in CASES:
        got = _served_full_document(cast(GraphState, st), doc_id)
        ok = got == expect
        print(f"[{'PASS' if ok else 'FAIL'}] {name:10} expect={expect} got={got}")
        failed += 0 if ok else 1
    if failed:
        raise SystemExit(f"{failed} 项失败")
    print("\n全部通过")


if __name__ == "__main__":
    main()
