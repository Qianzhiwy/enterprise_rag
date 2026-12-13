import re
from pathlib import Path
from langchain_docling import DoclingLoader

from ingestion.deduplicator import (
    SUPPORTED_EXTENSIONS,
    deduplicate_file_paths,
    deduplicate_documents,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "cloudway"


def generate_knowledge_id(knowledge_name: str) -> str:
    knowledge_id = knowledge_name.lower()
    knowledge_id = re.sub(
        r"[^a-z0-9]+",
        "_",
        knowledge_id,
    ).strip("_")

    return knowledge_id


def load_document(file_path: Path):
    loader = DoclingLoader(str(file_path))
    documents = loader.load()

    knowledge_name = file_path.stem.strip()

    document_id = f"{knowledge_name}_" f"{file_path.suffix.lower().lstrip('.')}"
    knowledge_id = generate_knowledge_id(knowledge_name)

    for document in documents:
        document.metadata["document_id"] = document_id
        document.metadata["knowledge_id"] = knowledge_id

    return documents


def load_cloudway_documents():

    print(f"知识库目录：{DATA_DIR}")

    # ==================================
    # 第一阶段：扫描文件
    # ==================================

    file_paths = []

    for file_path in DATA_DIR.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        file_paths.append(file_path)

    print(f"扫描到文件数量：{len(file_paths)}")

    # ==================================
    # 第二阶段：File Hash 去重
    # ==================================

    file_paths = deduplicate_file_paths(file_paths)

    print(f"File Hash 去重后：{len(file_paths)}")

    # ==================================
    # 第三阶段：Docling 解析
    # ==================================

    documents = []

    for file_path in file_paths:

        print(f"正在加载：{file_path}")

        file_documents = load_document(file_path)

        documents.extend(file_documents)

    print(f"Docling 解析后 Document 数量：" f"{len(documents)}")

    # ==================================
    # 第四阶段：Content Hash 去重
    # ==================================

    documents = deduplicate_documents(documents)

    print(f"Content Hash 去重后 Document 数量：" f"{len(documents)}")

    return documents


if __name__ == "__main__":

    documents = load_cloudway_documents()

    print(f"\n最终 Document 数量：" f"{len(documents)}")
