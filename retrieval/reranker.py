import os
import time

import requests

from openai import OpenAI
from langchain_core.documents import Document
from config import QWEN_API_KEY, QWEN_BASE_URL, RERANK_MODEL

from llm.errors import LLMError, LLMErrorCode, classify_exception
from observability.audit import DEFAULT_AUDIT
from observability.logging import get_logger
from observability.metrics import DEFAULT_METRICS

assert RERANK_MODEL is not None

RERANK_URL = (
    "https://dashscope.aliyuncs.com"
    "/api/v1/services/rerank"
    "/text-rerank/text-rerank"
)

RERANK_TIMEOUT = float(os.getenv("RERANK_TIMEOUT", "30"))
RERANK_MAX_RETRIES = int(os.getenv("RERANK_MAX_RETRIES", "2"))
RERANK_BACKOFF_BASE = float(os.getenv("RERANK_BACKOFF_BASE", "0.5"))

logger = get_logger("reranker")


class QwenReranker:

    def __init__(self, model: str = RERANK_MODEL, top_k: int = 5):
        self.model = model
        self.top_k = top_k

    def rerank(
        self, query: str, documents: list[Document]
    ) -> list[tuple[Document, float]]:

        if not documents:
            return []

        document_texts = [document.page_content for document in documents]

        headers = {
            "Authorization": (f"Bearer {QWEN_API_KEY}"),
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "input": {
                "query": query,
                "documents": document_texts,
            },
            "parameters": {
                "top_n": self.top_k,
                "return_documents": True,
            },
        }

        last_error: LLMError | None = None

        for attempt in range(1, RERANK_MAX_RETRIES + 2):
            began = time.perf_counter()
            try:
                response = requests.post(
                    RERANK_URL,
                    headers=headers,
                    json=payload,
                    timeout=RERANK_TIMEOUT,
                )
                response.raise_for_status()
                result = response.json()
                results = result["output"]["results"]
            except Exception as exc:
                latency_ms = int((time.perf_counter() - began) * 1000)
                code, retryable, status_code = classify_exception(exc)
                last_error = LLMError(
                    code,
                    f"{type(exc).__name__}: {exc}"[:300],
                    profile="reranker",
                    model=self.model,
                    retryable=retryable,
                    attempts=attempt,
                    status_code=status_code,
                )
                DEFAULT_METRICS.record("tool:reranker", latency_ms=latency_ms, ok=False)
                logger.warning(
                    "reranker 调用失败",
                    extra={
                        "attempt": attempt,
                        "max_attempts": RERANK_MAX_RETRIES + 1,
                        "error_code": code.value,
                        "retryable": retryable,
                        "latency_ms": latency_ms,
                    },
                )
                if retryable and attempt <= RERANK_MAX_RETRIES:
                    time.sleep(RERANK_BACKOFF_BASE * (2 ** (attempt - 1)))
                    continue
                DEFAULT_AUDIT.record_tool(
                    tool_name="reranker",
                    status="error",
                    latency_ms=latency_ms,
                    input_preview=query,
                    error_code=code.value,
                )
                raise last_error

            latency_ms = int((time.perf_counter() - began) * 1000)
            DEFAULT_METRICS.record("tool:reranker", latency_ms=latency_ms, ok=True)
            DEFAULT_AUDIT.record_tool(
                tool_name="reranker",
                status="ok",
                latency_ms=latency_ms,
                input_preview=query,
                tags={"documents": len(document_texts), "top_k": self.top_k},
            )
            logger.debug(
                "reranker 完成",
                extra={"latency_ms": latency_ms, "documents": len(document_texts)},
            )
            break

        reranked_documents = []

        for item in results:

            index = item["index"]

            score = item["relevance_score"]

            document = documents[index]

            reranked_documents.append(
                (
                    document,
                    score,
                )
            )

        return reranked_documents


if __name__ == "__main__":

    documents = [
        Document(
            page_content=(
                "CloudLux guests enjoy a fully "
                "customizable, haute-cuisine "
                "experience with seasonal tasting "
                "menus."
            )
        ),
        Document(
            page_content=(
                "Boeing 787 Dreamliner features "
                "180-degree lie-flat suites and "
                "advanced entertainment systems."
            )
        ),
        Document(
            page_content=(
                "CloudLux lounge access includes "
                "private suites, gourmet dining, "
                "premium beverages and spa facilities."
            )
        ),
    ]

    query = "What are the dining features " "of CloudLux?"

    reranker = QwenReranker(top_k=3)

    results = reranker.rerank(
        query=query,
        documents=documents,
    )

    for i, (
        document,
        score,
    ) in enumerate(
        results,
        start=1,
    ):

        print(f"\n===== Reranker Result {i} =====")
        print(f"Score: {score:.6f}")
        print(f"Content:\n" f"{document.page_content}")
