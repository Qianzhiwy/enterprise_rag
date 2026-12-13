import pickle
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

from ingestion.loader import load_cloudway_documents
from ingestion.splitter import split_documents
from ingestion.chunk_store import (
    save_chunks,
    load_chunks,
)

from observability.logging import get_logger

logger = get_logger("retrieval.bm25")

BASE_DIR = Path(__file__).resolve().parent.parent

BM25_INDEX_DIR = BASE_DIR / "indexes" / "bm25"

BM25_INDEX_PATH = BM25_INDEX_DIR / "bm25.pkl"


def build_bm25_index():

    documents = load_cloudway_documents()

    chunks = split_documents(documents)

    save_chunks(chunks)

    retriever = BM25Retriever.from_documents(chunks)

    BM25_INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        BM25_INDEX_PATH,
        "wb",
    ) as f:

        pickle.dump(
            retriever.vectorizer,
            f,
        )

    logger.info("BM25 索引构建完成", extra={"path": str(BM25_INDEX_PATH)})

    return retriever


class BM25SearchService:

    def __init__(
        self,
        k: int = 5,
    ):

        self.k = k

        # --------------------------------------------------
        # 1. 加载 Chunks
        # --------------------------------------------------

        self.chunks = load_chunks()

        # --------------------------------------------------
        # 2. 加载 BM25 Vectorizer
        # --------------------------------------------------

        if not BM25_INDEX_PATH.exists():

            raise FileNotFoundError(f"BM25 索引不存在：" f"{BM25_INDEX_PATH}")

        with open(
            BM25_INDEX_PATH,
            "rb",
        ) as f:

            vectorizer = pickle.load(f)

        # --------------------------------------------------
        # 3. 创建 Retriever
        # --------------------------------------------------

        self.retriever = BM25Retriever(
            vectorizer=vectorizer,
            docs=self.chunks,
            k=self.k,
        )

    def search(
        self,
        query: str,
        k: int | None = None,
    ) -> list[Document]:

        if k is not None:
            self.retriever.k = k

        return self.retriever.invoke(query)
