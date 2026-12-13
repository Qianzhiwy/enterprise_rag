from langchain_core.documents import Document
from langchain_postgres import PGVector

from config import POSTGRES_CONNECTION

from ingestion.embedding import (
    embedding_model,
)

COLLECTION_NAME = "cloudway"


class VectorSearchService:
    """
    向量搜索服务类，用于执行基于向量相似度的搜索操作。
    该类封装了与向量数据库的交互，提供了便捷的搜索接口。
    """

    def __init__(
        self,
        k: int = 5,  # 默认返回的搜索结果数量
    ):
        """
        初始化向量搜索服务。

        Args:
            k (int): 默认返回的搜索结果数量，默认为5
        """
        self.k = k  # 保存默认的搜索结果数量

        # 延迟初始化：PGVector 构造时会连数据库。
        # 如果放在 __init__，任何「import 到工具层」的地方都会因为数据库没起来而卡住。
        # 改成第一次真正检索时才连接，导入与单元测试都不再依赖数据库。
        self._vector_store: PGVector | None = None

    @property
    def vector_store(self) -> PGVector:
        if self._vector_store is None:
            self._vector_store = PGVector(
                embeddings=embedding_model,
                collection_name=COLLECTION_NAME,
                connection=POSTGRES_CONNECTION,
                use_jsonb=True,
            )
        return self._vector_store

    def search(
        self,
        query: str,
        k: int | None = None,
    ) -> list[Document]:

        if k is None:
            k = self.k

        return self.vector_store.similarity_search(
            query,
            k=k,
        )
