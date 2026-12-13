from collections import defaultdict
import hashlib
import os

from langchain_core.documents import Document

from ingestion.deduplicator import normalize_text

_FORMAT_SUFFIXES = ("_md", "_html", "_docx", "_pdf", "_pptx")
_DEDUPE_BY_STEM = os.getenv("DEDUPE_BY_STEM", "0") == "1"


def _doc_key(document_id: str) -> str:
    """把 Check Your Visa_md / _html / _pptx 归到同一份文档。

    为什么按 stem 而不是 document_id 计数：
        同一份文档在索引里有 5 个格式副本，document_id 各不相同。
        按 document_id 计，2 个名额会被两份同源副本吃掉，
        top_k=3 里经常全是"同一份内容的不同排版"，
        既挤掉真正不同的文档，又让模型以为要逐个 get_document 补全。
    """
    low = document_id.lower()
    for suffix in _FORMAT_SUFFIXES:
        if low.endswith(suffix):
            return document_id[: -len(suffix)]
    return document_id


def calculate_content_hash(document: Document) -> str:
    """
    计算 Chunk 内容 Hash。
    用于识别不同文件中内容相同的 Chunk。
    """

    normalized_text = normalize_text(document.page_content)

    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def diversify_rerank_results(
    reranked_results: list[tuple[Document, float]],
    top_k: int = 5,
    max_chunks_per_document: int = 2,
    max_chunks_per_knowledge: int = 3,
) -> list[tuple[Document, float]]:

    selected = []

    seen_chunk_ids = set()
    seen_content_hashes = set()

    document_counts = defaultdict(int)
    knowledge_counts = defaultdict(int)

    for document, score in reranked_results:

        chunk_id = document.metadata.get("chunk_id")
        document_id = document.metadata.get("document_id")
        knowledge_id = document.metadata.get("knowledge_id")

        if not chunk_id:
            raise ValueError("Document 缺少 chunk_id")

        if not document_id:
            raise ValueError("Document 缺少 document_id")
        doc_key = _doc_key(document_id)

        if not knowledge_id:
            raise ValueError("Document 缺少 knowledge_id")

        # 1. Chunk ID 去重
        if chunk_id in seen_chunk_ids:
            continue

        # 2. 内容去重
        content_hash = calculate_content_hash(document)

        if content_hash in seen_content_hashes:
            continue

        # 3. Document 数量限制
        if document_counts[doc_key] >= max_chunks_per_document:
            continue

        # 4. Knowledge 数量限制
        if knowledge_counts[knowledge_id] >= max_chunks_per_knowledge:
            continue

        selected.append((document, score))

        seen_chunk_ids.add(chunk_id)
        seen_content_hashes.add(content_hash)

        document_counts[doc_key] += 1
        knowledge_counts[knowledge_id] += 1

        if len(selected) >= top_k:
            break

    return selected
