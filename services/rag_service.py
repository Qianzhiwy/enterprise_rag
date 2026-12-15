import os
from typing import TypedDict, cast

from llm.gateway import get_gateway
from retrieval.hybrid import (
    hybrid_search,
    extract_rerank_candidates,
)
from retrieval.reranker import QwenReranker
from retrieval.diversity import diversify_rerank_results
from retrieval.context_builder import build_context
from prompts.knowledge_prompt import knowledge_prompt
from schemas.rag import RAGAnswer, RAGEvidence
from retrieval.bm25 import BM25SearchService
from retrieval.vector import VectorSearchService
from retrieval.window import expand_neighbors
from observability.logging import current_tenant_id
from retrieval.tenant_scope import allowed_documents
from retrieval.multi_query import (
    decompose,
    merge_knowledge_results,
    should_decompose,
)


def _multi_query_enabled() -> bool:
    """比较类问题是否做多路检索。默认关：实测对当前语料无收益。"""
    return os.getenv("MULTI_QUERY", "0") == "1"


class RAGResponse(TypedDict):
    answer: str
    citation_ids: list[int]
    citations: list[dict]


class RAGService:

    def __init__(
        self,
        retrieval_k: int = 20,
        knowledge_k: int = 8,
        rerank_candidate_k: int = 30,
        rerank_top_k: int = 10,
        final_top_k: int = 3,
    ):
        self.retrieval_k = retrieval_k
        self.knowledge_k = knowledge_k
        self.rerank_candidate_k = rerank_candidate_k
        self.rerank_top_k = rerank_top_k
        self.final_top_k = final_top_k

        self.bm25_service = BM25SearchService(k=retrieval_k)

        self.vector_service = VectorSearchService(k=retrieval_k)

        # --------------------------------------------------------
        # 统一模型网关：超时 / 重试 / 降级 / 审计都在网关里做
        # --------------------------------------------------------

        self.gateway = get_gateway()

        # --------------------------------------------------------
        # Reranker
        # --------------------------------------------------------

        self.reranker = QwenReranker(top_k=self.rerank_top_k)

    def _allowed(self, tenant_id: str | None) -> set[str] | None:
        """解析租户的检索范围。

        tenant_id 显式传入优先；否则读 contextvar（API 路径靠 require_principal 绑定）。
        两者都没有（"-"）= 进程内离线调用，按空集合处理，不开口子。
        """
        tid = tenant_id or current_tenant_id()
        if not tid or tid == "-":
            return set()
        return allowed_documents(tid)

    def answer(
        self,
        query: str,
        tenant_id: str | None = None,
    ) -> RAGResponse:

        allowed = self._allowed(tenant_id)

        # ========================================================
        # 1. Hybrid Retrieval
        # ========================================================

        knowledge_results = hybrid_search(
            query=query,
            bm25_service=self.bm25_service,
            vector_service=self.vector_service,
            k=self.knowledge_k,
            retrieval_k=self.retrieval_k,
            rrf_k=60,
            knowledge_top_n_documents=2,
            allowed_document_ids=allowed,
        )

        # ========================================================
        # 2. Extract Reranker Candidates
        # ========================================================

        candidates = extract_rerank_candidates(
            knowledge_results=knowledge_results,
            max_chunks_per_document=3,
            max_candidates=self.rerank_candidate_k,
        )

        documents = [document for document, _ in candidates]

        # ========================================================
        # 3. Reranker
        # ========================================================

        reranked_results = self.reranker.rerank(
            query=query,
            documents=documents,
        )

        # ========================================================
        # 4. Diversity / Dedup
        # ========================================================

        final_results = diversify_rerank_results(
            reranked_results=reranked_results,
            top_k=self.final_top_k,
            max_chunks_per_document=2,
            max_chunks_per_knowledge=3,
        )

        final_results = expand_neighbors(final_results, window=1)

        # ========================================================
        # 5. Context Builder
        # ========================================================

        context, sources = build_context(final_results)

        # ========================================================
        # 6. Prompt
        # ========================================================

        prompt_value = knowledge_prompt.invoke(
            {
                "context": context,
                "question": query,
            }
        )
        messages = prompt_value.to_messages()

        # ========================================================
        # 7. LLM（经网关调用，结构化输出）
        # ========================================================

        llm_result = self.gateway.chat(
            messages,
            profile="main",
            structured=RAGAnswer,
            tags={"stage": "rag_answer"},
        )

        result = cast(RAGAnswer, llm_result.parsed)

        # ========================================================
        # 8. Structured Output
        # ========================================================

        answer = result.answer

        citation_ids = result.citation_ids

        # ========================================================
        # 9. Citation Mapping
        # ========================================================

        source_map = {source["index"]: source for source in sources}

        citations = []

        for citation_id in citation_ids:

            source = source_map.get(citation_id)

            if source is None:
                continue

            citations.append(source)

        # ========================================================
        # 10. 返回统一结果
        # ========================================================

        return {
            "answer": answer,
            "citation_ids": citation_ids,
            "citations": citations,
        }

    def retrieve_evidence(
        self,
        query: str,
        tenant_id: str | None = None,
    ) -> RAGEvidence:

        allowed = self._allowed(tenant_id)

        try:
            # 比较类问题：拆成 2 个子查询各检索一次，合并后统一重排。
            # 只影响检索，工具接口和 Agent 循环都不变。
            queries = [query]
            if _multi_query_enabled() and should_decompose(query):
                queries = decompose(query)

            if len(queries) > 1:
                knowledge_results = merge_knowledge_results(
                    [
                        hybrid_search(
                            query=sub_query,
                            bm25_service=self.bm25_service,
                            vector_service=self.vector_service,
                            k=self.knowledge_k,
                            retrieval_k=self.retrieval_k,
                            rrf_k=60,
                            knowledge_top_n_documents=2,
                            allowed_document_ids=allowed,
                        )
                        for sub_query in queries
                    ],
                    top_k=self.knowledge_k,
                )
            else:
                knowledge_results = hybrid_search(
                    query=query,
                    bm25_service=self.bm25_service,
                    vector_service=self.vector_service,
                    k=self.knowledge_k,
                    retrieval_k=self.retrieval_k,
                    rrf_k=60,
                    knowledge_top_n_documents=2,
                    allowed_document_ids=allowed,
                )

            candidates = extract_rerank_candidates(
                knowledge_results=knowledge_results,
                max_chunks_per_document=3,
                max_candidates=self.rerank_candidate_k,
            )

            documents = [document for document, _ in candidates]

            reranked_results = self.reranker.rerank(
                query=query,
                documents=documents,
            )

            final_results = diversify_rerank_results(
                reranked_results=reranked_results,
                top_k=self.final_top_k,
                max_chunks_per_document=2,
                max_chunks_per_knowledge=3,
            )

            final_results = expand_neighbors(final_results, window=1)

            context, sources = build_context(final_results)

            if not sources:
                return {
                    "status": "no_results",
                    "context": "",
                    "citations": [],
                    "error": None,
                }

            return {
                "status": "success",
                "context": context,
                "citations": sources,
                "error": None,
            }

        except Exception as e:
            return {
                "status": "error",
                "context": "",
                "citations": [],
                "error": str(e),
            }
