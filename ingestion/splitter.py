from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

KNOWLEDGE_BASE_ID = "cloudway"


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(documents)

    # 用于记录每个 document 当前生成到第几个 chunk
    document_chunk_indexes = {}

    for chunk in chunks:
        document_id = chunk.metadata.get("document_id", "")

        if not document_id:
            raise ValueError("Chunk 缺少 document_id，请检查 loader.py")

        # 当前 document 的 chunk_index
        chunk_index = document_chunk_indexes.get(document_id, 0)
        document_chunk_indexes[document_id] = chunk_index + 1

        source = chunk.metadata.get("source", "")

        if source:
            path = Path(source)

            chunk.metadata["file_name"] = path.name.strip()
            chunk.metadata["file_type"] = path.suffix.lower().lstrip(".")

        chunk.metadata["company"] = "CloudWay"

        # ==============================
        # Chunk Identity
        # ==============================

        # Knowledge Base
        chunk.metadata["knowledge_base_id"] = KNOWLEDGE_BASE_ID

        # Knowledge ID
        if not chunk.metadata.get("knowledge_id"):
            raise ValueError("Chunk 缺少 knowledge_id，" "请检查 loader.py")

        # Document
        chunk.metadata["document_id"] = document_id

        # Chunk
        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["chunk_id"] = f"{document_id}_{chunk_index:04d}"
    return chunks
