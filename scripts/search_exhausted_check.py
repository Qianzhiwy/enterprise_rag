"""连续无结果收手验收：只看当前这一串，遇到有结果的就清零。"""

from graph.agent_loop import _consecutive_empty_searches
from typing import cast
from graph.state import GraphState


def entry(status: str, citations: list) -> dict:
    return {"name": "knowledge_search", "status": status, "citations": citations}


def state(*audits) -> dict:
    return {"tool_audit": list(audits)}


CASES = [
    ("三次空手", state(entry("ok", []), entry("ok", []), entry("ok", [])), 3),
    ("空-中-空", state(entry("ok", []), entry("ok", [{"i": 1}]), entry("ok", [])), 1),
    ("有结果清零", state(entry("ok", [{"i": 1}])), 0),
    ("没搜过", state(), 0),
    ("错误也算空手", state(entry("error", [])), 1),
    (
        "混了别的工具",
        state(
            entry("ok", []), {"name": "get_document", "status": "ok", "citations": []}
        ),
        1,
    ),
]


def main() -> None:
    failed = 0
    for name, st, expect in CASES:
        got = _consecutive_empty_searches(cast(GraphState, st))
        ok = got == expect
        print(f"[{'PASS' if ok else 'FAIL'}] {name:12} expect={expect} got={got}")
        failed += 0 if ok else 1
    if failed:
        raise SystemExit(f"{failed} 项失败")
    print("\n全部通过")


if __name__ == "__main__":
    main()
