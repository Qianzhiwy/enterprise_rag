import pickle

from pathlib import Path
from langchain_core.documents import Document

from observability.logging import get_logger

logger = get_logger("ingestion.chunk_store")

BASE_DIR = Path(__file__).resolve().parent.parent

INDEX_DIR = BASE_DIR / "indexes" / "bm25"

CHUNK_STORE_PATH = INDEX_DIR / "chunks.pkl"


def save_chunks(chunks: list[Document]) -> None:
    """
    保存切分后的 Chunks。
    """

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    with open(CHUNK_STORE_PATH, "wb") as f:
        pickle.dump(chunks, f)

    logger.info("Chunks 已保存", extra={"path": str(CHUNK_STORE_PATH), "count": len(chunks)})


def load_chunks() -> list[Document]:
    """
    加载已经保存后的 Chunks。
    """

    if not CHUNK_STORE_PATH.exists():
        raise FileNotFoundError(f"Chunks 索引不存在：{CHUNK_STORE_PATH}")

    with open(CHUNK_STORE_PATH, "rb") as f:
        chunks = pickle.load(f)

    logger.debug("Chunks 已加载", extra={"path": str(CHUNK_STORE_PATH), "count": len(chunks)})

    return chunks
