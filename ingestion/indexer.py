from langchain_postgres import PGVector

from config import POSTGRES_CONNECTION
from ingestion.splitter import split_documents
from ingestion.loader import load_cloudway_documents
from ingestion.embedding import embedding_model

COLLECTION_NAME = "cloudway"


def build_vector_store(recreate: bool = False):
    print("开始加载文档...")

    documents = load_cloudway_documents()

    print(f"Document 数量: {len(documents)} ")
    print("开始切分文档...")

    chunks = split_documents(documents)

    print(f"Chunk 数量: {len(chunks)} ")

    print("\n========== Chunk Metadata 检查 ==========")

    for chunk in chunks[:5]:
        print(chunk.metadata)

    print("开始连接 PostgreSQL...")

    vector_store = PGVector(
        embeddings=embedding_model,
        collection_name=COLLECTION_NAME,
        connection=POSTGRES_CONNECTION,
        use_jsonb=True,
    )

    if recreate:
        print("删除旧 Vector Index...")
        vector_store.delete_collection()
        print("旧 Vector Index 删除完成")

        vector_store = PGVector(
            embeddings=embedding_model,
            collection_name=COLLECTION_NAME,
            connection=POSTGRES_CONNECTION,
            use_jsonb=True,
        )

    print("开始写入向量...")

    batch_size = 20

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]

        print(
            f"正在写入："
            f"{i + 1} - "
            f"{min(i + batch_size, len(chunks))} / "
            f"{len(chunks)}"
        )

        vector_store.add_documents(batch)

    print("向量数据库创建完成！")

    return vector_store


if __name__ == "__main__":
    build_vector_store(recreate=True)
