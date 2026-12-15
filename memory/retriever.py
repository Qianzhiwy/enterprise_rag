from memory.vector_store import search_memories
from observability.audit import DEFAULT_AUDIT
from observability.logging import get_logger

logger = get_logger("memory.retriever")


def retrieve_memories(
    tenant_id: str,
    user_id: str,
    query: str,
    max_memories: int = 5,
    max_distance: float | None = None,
) -> list[str]:
    """
    根据当前问题检索用户长期记忆。

    参数：
    tenant_id：
        当前租户。

    user_id：
        当前用户。

    query：
        当前经过 Query Rewrite 后的问题。

    max_memories：
        最多返回多少条 Memory。

    max_distance：
        可选的相似度距离阈值。
        pgvector cosine distance 越小越相似。

    可用性约定：长期记忆是"锦上添花"，不是回答的必需品。
    检索失败（embedding 欠费、向量库超时等）时降级为空列表，
    绝不把异常抛给上层——否则一条可选路径能打穿整个对话请求。
    """

    try:
        results = search_memories(
            tenant_id=tenant_id,
            user_id=user_id,
            query=query,
            top_k=max_memories,
        )
    except Exception as exc:
        logger.warning(
            "长期记忆检索失败，降级为空",
            extra={"error": f"{type(exc).__name__}: {exc}"[:200]},
        )
        try:
            DEFAULT_AUDIT.record_step(
                node="memory_retrieve",
                status="degraded",
                latency_ms=0,
                tags={"error": type(exc).__name__},
            )
        except Exception:
            # 审计自身也可能因 DB 挂而失败；降级路径上不能再抛
            pass
        return []

    if max_distance is not None:
        results = [result for result in results if result["distance"] <= max_distance]

    return [result["content"] for result in results]
