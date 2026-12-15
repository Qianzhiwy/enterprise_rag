"""比较类问题的检索分解（Step 9）。

Comparative 问题要两份文档的信息，单轮一次检索只命中一侧，
Agent 只能串行补搜，多轮下来撞 token 预算。
这里把问题拆成两个子查询，各检索一次再合并，一次拿全。

只在检索层生效：工具接口、Agent 循环、审批链路都不变。
"""

import json

from langchain_core.messages import HumanMessage

from llm.gateway import get_gateway
from observability.logging import get_logger

logger = get_logger("multi_query")

# 只在这些信号出现时才付"多一路检索"的成本。
_COMPARATIVE_MARKERS = (
    " vs",
    "versus",
    "compare",
    "compared",
    "difference between",
    "区别",
    "差异",
    "对比",
    "相比",
    "有什么不同",
)

_DECOMPOSE_PROMPT = """把下面的比较类问题拆成 2 个独立的检索子问题，
分别对应被比较的两个对象。每个子问题要能单独检索。

只输出 JSON，格式：{{"queries": ["子问题1", "子问题2"]}}，不要任何解释。

问题：{question}
"""


def should_decompose(query: str) -> bool:
    q = query.lower()
    return any(marker in q for marker in _COMPARATIVE_MARKERS)


def _extract_json(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no json object found")
    return text[start : end + 1]


def decompose(query: str, n: int = 2) -> list[str]:
    """返回子查询列表；任何异常都退回 [query]，调用方照常单路检索。

    分解失败绝不能影响主链路——它只是检索优化，不是必需品。
    """
    try:
        result = get_gateway().chat(
            [HumanMessage(content=_DECOMPOSE_PROMPT.format(question=query))],
            profile="fast",
            tags={"stage": "multi_query"},
        )
        data = json.loads(_extract_json(str(result.content or "")))
        queries = [str(q).strip() for q in data.get("queries") or [] if str(q).strip()]
        if len(queries) >= 2:
            return queries[:n]
        logger.warning("分解结果不足 2 个子查询", extra={"got": len(queries)})
    except Exception as exc:
        logger.warning(
            "查询分解失败，退回单路检索",
            extra={"error": f"{type(exc).__name__}: {exc}"[:200]},
        )
    return [query]


def merge_knowledge_results(
    results: list[list[dict]],
    top_k: int,
) -> list[dict]:
    """合并多路子查询的检索结果。

    同 knowledge_id 的分数累加（两路都命中 = 更相关，天然加权），
    同 document_id 保留高分那份，最后按总分重排。

    这个累加是刻意的：RRF 分数本身就是"排名倒数之和"，
    多一路命中说明有多条证据链指向它，加权合理。
    """
    merged: dict[str, dict] = {}

    for knowledge_results in results:
        for entry in knowledge_results:
            kid = str(entry.get("knowledge_id") or "")
            if not kid:
                continue

            slot = merged.setdefault(
                kid, {"knowledge_id": kid, "score": 0.0, "documents": []}
            )
            slot["score"] += float(entry.get("score") or 0.0)

            known = {d.get("document_id"): d for d in slot["documents"]}
            for doc in entry.get("documents") or []:
                did = doc.get("document_id")
                old = known.get(did)
                if old is None or float(doc.get("score") or 0) > float(
                    old.get("score") or 0
                ):
                    known[did] = doc
            slot["documents"] = sorted(
                known.values(),
                key=lambda d: float(d.get("score") or 0),
                reverse=True,
            )[:2]

    return sorted(merged.values(), key=lambda e: e["score"], reverse=True)[:top_k]
