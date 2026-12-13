from langchain_core.documents import Document
from collections import defaultdict

from retrieval.bm25 import BM25SearchService

from retrieval.vector import VectorSearchService

from observability.logging import get_logger

logger = get_logger("retrieval")


def _keep_allowed(docs: list[Document], allowed: set[str]) -> list[Document]:
    return [d for d in docs if d.metadata.get("document_id") in allowed]


# ============================================================
# RRF(Reciprocal Rank Fusion倒数排名融合)
# ============================================================


def reciprocal_rank_fusion(
    results_lists: list[list[Document]], rrf_k: int = 60
) -> list[tuple[Document, float]]:
    """
    使用 Reciprocal Rank Fusion 对多个检索结果进行融合。

    返回：
        [
            (Document, rrf_score),
            ...
        ]

    注意：
    - chunk_id 用于判断两个 Retriever 返回的是否是同一个 Chunk
    - rrf_score 会保留下来，供后面的 Knowledge 聚合使用
    """

    scores = defaultdict(float)
    documents = {}

    for results in results_lists:

        for rank, document in enumerate(results, start=1):

            # 使用 chunk_id 作为唯一标识
            chunk_id = document.metadata.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    "Document 缺少 chunk_id，"
                    "请检查 splitter.py 是否正确生成 metadata"
                )

            # RRF Score
            scores[chunk_id] += 1 / (rrf_k + rank)

            # 保存 Document
            documents[chunk_id] = document

    ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [(documents[chunk_id], score) for chunk_id, score in ranked_results]


# ============================================================
# Knowledge 聚合
# ============================================================


def aggregate_by_document(
    rrf_results: list[tuple[Document, float]],
) -> dict:
    """
    第一层聚合：

    Chunk
      ↓
    Document

    一个 Document 可能包含多个 Chunk。

    Document Score：
        取该 Document 最高的 Chunk RRF Score。
    """

    document_groups = defaultdict(list)

    for document, score in rrf_results:

        document_id = document.metadata.get("document_id")

        if not document_id:
            raise ValueError("Document 缺少 document_id")

        document_groups[document_id].append(
            (
                document,
                score,
            )
        )

    document_results = {}

    for document_id, chunks in document_groups.items():

        chunks.sort(
            key=lambda x: x[1],
            reverse=True,
        )

        best_document, best_score = chunks[0]

        document_results[document_id] = {
            "document_id": document_id,
            "knowledge_id": (best_document.metadata.get("knowledge_id")),
            "score": best_score,
            "chunks": chunks,
        }

    return document_results


def aggregate_by_knowledge(
    rrf_results: list[tuple[Document, float]],
    top_n_documents: int = 2,
) -> list[dict]:
    """
    第二层聚合：

    Chunk
      ↓
    Document
      ↓
    Knowledge

    Knowledge Score：
        取该 Knowledge 下
        Top-N Document Score
        进行求和。
    """

    # ==================================
    # 第一层：
    # Chunk → Document
    # ==================================

    document_results = aggregate_by_document(rrf_results)

    # ==================================
    # 第二层：
    # Document → Knowledge
    # ==================================

    knowledge_groups = defaultdict(list)

    for document_id, document_info in document_results.items():

        knowledge_id = document_info["knowledge_id"]

        if not knowledge_id:
            raise ValueError("Document 缺少 knowledge_id")

        knowledge_groups[knowledge_id].append(document_info)

    knowledge_results = []

    for knowledge_id, documents in knowledge_groups.items():

        # Document 按分数排序
        documents.sort(
            key=lambda x: x["score"],
            reverse=True,
        )

        # 只取 Top-N Document
        top_documents = documents[:top_n_documents]

        knowledge_score = sum(document["score"] for document in top_documents)

        knowledge_results.append(
            {
                "knowledge_id": knowledge_id,
                "score": knowledge_score,
                "documents": top_documents,
            }
        )

    # Knowledge 最终排序
    knowledge_results.sort(
        key=lambda x: x["score"],
        reverse=True,
    )

    return knowledge_results


def extract_rerank_candidates(
    knowledge_results: list[dict],
    max_chunks_per_document: int = 3,
    max_candidates: int = 30,
) -> list[tuple[Document, float]]:
    """
    从 Knowledge 聚合结果中提取 Reranker 候选 Chunk。

    返回：
        [
            (Document, rrf_score),
            ...
        ]
    """

    candidates = []
    seen_chunk_ids = set()

    for knowledge in knowledge_results:

        for document_info in knowledge["documents"]:

            chunks = document_info["chunks"]

            # 按 RRF 分数从高到低排序
            chunks = sorted(
                chunks,
                key=lambda x: x[1],
                reverse=True,
            )

            # 每个 Document 最多取 N 个 Chunk
            chunks = chunks[:max_chunks_per_document]

            for document, rrf_score in chunks:

                chunk_id = document.metadata.get("chunk_id")

                if not chunk_id:
                    raise ValueError("Reranker Candidate 缺少 chunk_id")

                # 防止同一个 Chunk 重复进入候选集
                if chunk_id in seen_chunk_ids:
                    continue

                seen_chunk_ids.add(chunk_id)

                candidates.append(
                    (
                        document,
                        rrf_score,
                    )
                )

    # 所有候选按照 RRF Score 排序
    candidates.sort(
        key=lambda x: x[1],
        reverse=True,
    )

    return candidates[:max_candidates]


# ============================================================
# Hybrid Search
# ============================================================


def hybrid_search(
    query: str,
    bm25_service: BM25SearchService,
    vector_service: VectorSearchService,
    k: int = 5,
    retrieval_k: int = 20,
    rrf_k: int = 60,
    knowledge_top_n_documents: int = 3,
    allowed_document_ids: set[str] | None = None,
) -> list[dict]:
    """
    Hybrid Retrieval：

        Query
          ↓
        BM25
          +
        Vector
          ↓
        RRF
          ↓
        Knowledge Aggregation
          ↓
        Top-K Knowledge

    参数：

        k：
            最终返回多少个 Knowledge

        retrieval_k：
            BM25 / Vector 各自召回多少个 Chunk

        rrf_k：
            RRF 参数

        knowledge_top_n_documents
            一个 Knowledge 使用多少个最高 RRF Score
            的 Chunk 计算 Knowledge Score
    """

    # 受限租户过滤会丢召回，先把 retrieval_k 放大补偿；
    # 全开租户（None）保持原值，评测基线零影响
    if allowed_document_ids is not None:
        retrieval_k = max(retrieval_k, 60)

    # ========================================================
    # 1. BM25
    # ========================================================

    logger.debug("BM25 检索开始", extra={"retrieval_k": retrieval_k})

    bm25_results = bm25_service.search(
        query,
        k=retrieval_k,
    )

    # ========================================================
    # 2. Vector
    # ========================================================

    logger.debug("向量检索开始", extra={"retrieval_k": retrieval_k})

    vector_results = vector_service.search(
        query,
        k=retrieval_k,
    )

    # ========================================================
    # 2.5 租户过滤（在融合之前，避免他人数据参与打分）
    # ========================================================

    if allowed_document_ids is not None:
        bm25_results = _keep_allowed(bm25_results, allowed_document_ids)
        vector_results = _keep_allowed(vector_results, allowed_document_ids)

    # ========================================================
    # 3. RRF
    # ========================================================

    logger.debug("RRF 融合开始", extra={"rrf_k": rrf_k})

    rrf_results = reciprocal_rank_fusion(
        [
            bm25_results,
            vector_results,
        ],
        rrf_k=rrf_k,
    )

    # ========================================================
    # 4. Knowledge Aggregation
    # ========================================================

    knowledge_results = aggregate_by_knowledge(
        rrf_results,
        top_n_documents=knowledge_top_n_documents,
    )

    return knowledge_results[:k]


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

    query = "What are the dining features of CloudLux?"

    bm25_service = BM25SearchService()

    vector_service = VectorSearchService()

    results = hybrid_search(
        query=query,
        bm25_service=bm25_service,
        vector_service=vector_service,
        # 最终返回 Top 5 Knowledge
        k=5,
        # BM25 / Vector 各召回 Top 20 Chunk
        retrieval_k=20,
        # RRF 参数
        rrf_k=60,
        # 每个 Knowledge 最多使用 3 个 Chunk
        # 计算 Knowledge Score
        knowledge_top_n_documents=2,
    )
