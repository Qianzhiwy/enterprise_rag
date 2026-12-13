"""验收邻块扩展：把 chunk 36 扩成窗口块，确认答案被缝回来。

为什么单独写脚本而不是 python -c：
PowerShell 会把代码里的双引号当自己的参数分隔符剥掉一层，
传过去就成了 `rindexes\\bm25\\chunks.pkl` 这种裸变量，SyntaxError。
"""

import re
from pathlib import Path

from retrieval.window import expand_neighbors
from ingestion.chunk_store import load_chunks

DOC_ID = "Mumbai Inbound & Outbound Flights_docx"
TARGET_INDEX = 36
ANSWER = "11h 00m"


def pick_chunk():
    for chunk in load_chunks():
        if (
            chunk.metadata.get("document_id") == DOC_ID
            and int(chunk.metadata.get("chunk_index") or 0) == TARGET_INDEX
        ):
            return chunk
    raise SystemExit(
        f"没找到 {DOC_ID} 的第 {TARGET_INDEX} 块，先确认索引文件是否被重新生成过"
    )


def main() -> None:
    chunk = pick_chunk()
    original = re.sub(r"\s+", " ", chunk.page_content).strip()

    print(f"原块：{len(original)} 字")
    print(f"  含 {ANSWER}: {ANSWER in original}")
    print(f"  含 Sydney : {'Sydney' in original}")

    expanded = expand_neighbors([(chunk, 0.9)], window=1)
    document = expanded[0][0]
    text = re.sub(r"\s+", " ", document.page_content).strip()

    print(
        f"\n窗口块：{len(expanded)} 块 / {len(text)} 字 / window={document.metadata.get('window')}"
    )
    print(f"  含 {ANSWER}: {ANSWER in text}")
    print(f"  含 Sydney : {'Sydney' in text}")

    assert ANSWER in text, "扩展后仍然没有答案，说明窗口没覆盖到 chunk 37"
    print("\nPASS：答案已在窗口块内，模型不需要再调 get_document")


if __name__ == "__main__":
    main()
