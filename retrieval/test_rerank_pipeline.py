from retrieval.hybrid import (
    hybrid_search,
    extract_rerank_candidates,
)

from retrieval.reranker import QwenReranker
from retrieval.diversity import (
    diversify_rerank_results,
)
from retrieval.context_builder import build_context
from retrieval.bm25 import BM25SearchService
from retrieval.vector import VectorSearchService


def main():

    query = "What are the dining features " "of CloudLux?"

    print("\n========== Step 1: Hybrid Search ==========")

    bm25_service = BM25SearchService(k=5)

    vector_service = VectorSearchService(k=5)

    knowledge_results = hybrid_search(
        query=query,
        bm25_service=bm25_service,
        vector_service=vector_service,
        # 多召回一些 Knowledge
        k=8,
        # BM25 / Vector 各召回 20
        retrieval_k=20,
        rrf_k=60,
        knowledge_top_n_documents=2,
    )

    print(f"\nHybrid Knowledge 数量：" f"{len(knowledge_results)}")

    print("\n========== Step 2: Candidate Chunks ==========")

    candidates = extract_rerank_candidates(
        knowledge_results=knowledge_results,
        max_chunks_per_document=3,
        max_candidates=30,
    )

    print("\n========== Step 3: Reranker ==========")

    documents = [document for document, _ in candidates]

    reranker = QwenReranker(top_k=5)

    reranked_results = reranker.rerank(
        query=query,
        documents=documents,
    )

    # 4. Diversity / Dedup
    final_results = diversify_rerank_results(
        reranked_results=reranked_results,
        top_k=5,
        max_chunks_per_document=2,
        max_chunks_per_knowledge=3,
    )

    context = build_context(final_results)

    print("\n===== Final Context Candidates =====")

    print("\n")
    print("=" * 80)
    print("FINAL CONTEXT")
    print("=" * 80)
    print(context)


if __name__ == "__main__":
    main()
