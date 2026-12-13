from langchain.embeddings import init_embeddings

from config import QWEN_API_KEY, QWEN_BASE_URL

embedding_model = init_embeddings(
    model="qwen3.7-text-embedding",
    provider="openai",
    api_key=QWEN_API_KEY,
    base_url=QWEN_BASE_URL,
    check_embedding_ctx_length=False,
)


if __name__ == "__main__":
    text = "CloudLux guests enjoy a fully customizable dining experience."

    vector = embedding_model.embed_query(text)

    print("向量维度：", len(vector))
    print("前 10 个值：", vector[:10])
