"""
调试脚本：检查切分后的 chunk 元数据是否符合预期。

注意：这里只是索引/切分的自检工具，不是服务入口。
模型调用请统一走 llm/gateway.py，不要在这里单独 init 模型。
"""

from ingestion.loader import load_cloudway_documents
from ingestion.splitter import split_documents

documents = load_cloudway_documents()
chunks = split_documents(documents)


for i, chunk in enumerate(chunks[:5]):
    print("=" * 80)
    print("knowledge_id:", chunk.metadata.get("knowledge_id"))
    print("document_id:", chunk.metadata.get("document_id"))
    print("chunk_id:", chunk.metadata.get("chunk_id"))
    print("chunk_index:", chunk.metadata.get("chunk_index"))
    print("file_name:", chunk.metadata.get("file_name"))
    print("content:", chunk.page_content[:100])
