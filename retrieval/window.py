"""命中块的邻块扩展（small-to-big 的在线版）。

chunk 是切分单元，不是语义单元。表格的一行、条款的前半句会被切到相邻块里，
单独拿命中块喂模型等于给它看半句话。

Mumbai→Sydney 那题就是标本：实体名在 chunk 36 的最后一个词，
Travel Time 在 chunk 37 的第一个词，两块各自都不完整。
"""

from collections import defaultdict
from functools import lru_cache

from langchain_core.documents import Document

from ingestion.chunk_store import load_chunks


@lru_cache(maxsize=1)
def _by_document() -> dict[str, list[Document]]:
    """按 document_id 分组的全量 chunk，进程内只加载一次。"""
    grouped: dict[str, list[Document]] = defaultdict(list)
    for chunk in load_chunks():
        document_id = str(chunk.metadata.get("document_id") or "")
        if document_id:
            grouped[document_id].append(chunk)

    for chunks in grouped.values():
        chunks.sort(key=lambda c: int(c.metadata.get("chunk_index") or 0))

    return grouped


def expand_neighbors(
    results: list[tuple[Document, float]],
    window: int = 1,
) -> list[tuple[Document, float]]:
    """把每个命中块替换成 [i-window, i+window] 的拼接块。

    分数沿用命中块的分数：扩展只补上下文，不参与排序。
    已经覆盖过的下标会被跳过，避免两个相邻命中块扩出重复内容。
    """
    if window <= 0:
        return results

    grouped = _by_document()
    covered: dict[str, set[int]] = defaultdict(set)
    expanded: list[tuple[Document, float]] = []

    for document, score in results:
        document_id = str(document.metadata.get("document_id") or "")
        index = int(document.metadata.get("chunk_index") or 0)
        chunks = grouped.get(document_id)

        if not chunks:
            expanded.append((document, score))  # 拿不到索引就原样返回
            continue

        if index in covered[document_id]:
            continue  # 这个位置已经被前一个窗口包含

        lo = max(0, index - window)
        hi = min(len(chunks) - 1, index + window)
        window_chunks = chunks[lo : hi + 1]

        covered[document_id].update(range(lo, hi + 1))

        text = "\n".join(str(c.page_content).strip() for c in window_chunks)
        metadata = dict(document.metadata)
        metadata["window"] = f"{lo}-{hi}"  # 排查用：这个块是扩出来的

        expanded.append((Document(page_content=text, metadata=metadata), score))

    return expanded
