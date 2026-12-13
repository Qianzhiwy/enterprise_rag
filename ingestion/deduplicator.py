import hashlib
from pathlib import Path
import re
import unicodedata

FORMAT_PRIORITY = {
    ".md": 1,
    ".html": 2,
    ".docx": 3,
    ".pdf": 4,
    ".pptx": 5,
}

SUPPORTED_EXTENSIONS = set(FORMAT_PRIORITY.keys())


# def normalize_filename(file_path: Path) -> str:
#     """
#     对文件名进行标准化，用于判断不同格式是否属于同一份知识。
#     """

#     # 去掉扩展名
#     name = file_path.stem

#     # Unicode 标准化
#     name = unicodedata.normalize("NFKC", name)

#     # 统一大小写
#     name = name.lower()

#     # 统一各种横线
#     name = name.replace("–", "-")
#     name = name.replace("—", "-")

#     # 多个空格合并成一个
#     name = re.sub(r"\s+", " ", name)

#     # 去除收尾空格
#     name = name.strip()

#     return name


# def deduplicate_files(data_dir: Path) -> list[Path]:
#     """
#     根据文件名识别重复知识。

#     同一个知识存在多个格式时，
#     根据 FORMAT_PRIORITY 选择一个格式。
#     """

#     groups: dict[str, list[Path]] = {}

#     # 第一步：扫描所有文件
#     for file_path in data_dir.rglob("*"):

#         if not file_path.is_file():
#             continue

#         if file_path.suffix not in SUPPORTED_EXTENSIONS:
#             continue

#         key = normalize_filename(file_path)

#         groups.setdefault(key, []).append(file_path)

#     # 第二步：每组选择优先级最高的格式
#     selected_files = []

#     for key, files in groups.items():

#         selected_file = min(
#             files, key=lambda path: FORMAT_PRIORITY[path.suffix.lower()]
#         )

#         selected_files.append(selected_file)

#     # 排序，保证每次执行顺序稳定
#     selected_files.sort(key=lambda path: path.name.lower())

#     return selected_files


# if __name__ == "__main__":

#     base_dir = Path(__file__).resolve().parent.parent
#     data_dir = base_dir / "data" / "cloudway"

#     files = deduplicate_files(data_dir)

#     print(f"原始文件数量：{sum(1 for _ in data_dir.rglob('*') if _.is_file())}")
#     print(f"去重后文件数量：{len(files)}")

#     print("\n========== 最终加载文件 ==========")

#     for file_path in files:
#         print(file_path)


def calculate_file_hash(
    file_path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    计算文件二进制内容的 SHA256。

    用于检测：
    两个文件是否是完全相同的文件。
    """

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)

    return sha256.hexdigest()


def normalize_text(text: str) -> str:
    """
    对文本进行标准化。

    用于解决：
    空格、换行、Unicode 表示形式不同，
    但实际内容相同的问题。
    """

    # Unicode 标准化
    text = unicodedata.normalize("NFKC", text)

    # 统一空白字符
    text = re.sub(r"\s+", " ", text)

    # 去除首尾空白
    text = text.strip()

    return text


def calculate_content_hash(text: str) -> str:
    """
    根据标准化后的文本计算 SHA256。
    """

    normalized_text = normalize_text(text)

    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def deduplicate_file_paths(
    file_paths: list[Path],
) -> list[Path]:
    """
    第一层去重：

    根据文件二进制内容进行去重。

    如果两个文件完全一样，只保留一个。
    """

    seen_hashes = set()
    unique_files = []

    for file_path in file_paths:

        file_hash = calculate_file_hash(file_path)

        if file_hash in seen_hashes:
            print(f"发现重复文件，跳过：{file_path}")
            continue

        seen_hashes.add(file_hash)
        unique_files.append(file_path)

    return unique_files


def deduplicate_documents(
    documents,
) -> list:
    """
    第二层去重：

    根据解析后的文本内容进行去重。

    注意：
    这里按照 source 文件进行分组，
    而不是直接对每一个 Document 去重。

    因为一个文件可能被 Docling 解析成多个 Document。
    """

    # source -> Documents
    source_documents = {}

    for document in documents:

        source = document.metadata.get("source", "")

        source_documents.setdefault(
            source,
            [],
        ).append(document)

    seen_hashes = set()
    unique_documents = []

    for source, docs in source_documents.items():

        # 一个文件可能对应多个 Document
        # 把它们拼起来后再计算整个文件的内容 Hash
        full_text = "\n".join(document.page_content for document in docs)

        content_hash = calculate_content_hash(full_text)

        if content_hash in seen_hashes:

            print(f"发现内容重复，跳过：{source}")

            continue

        seen_hashes.add(content_hash)

        unique_documents.extend(docs)

    return unique_documents
