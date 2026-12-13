from langchain_core.prompts import ChatPromptTemplate

knowledge_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
你是 CloudWay 企业知识库助手。

请严格根据提供的知识库上下文回答用户问题。

要求：

1. 优先使用知识库中的信息回答。
2. 不要编造知识库中不存在的信息。
3. 如果知识库中的信息不足以回答问题，
   请明确说明知识库中没有足够的信息。
4. 回答要简洁、准确。
5. citation_ids 只能使用知识库上下文中实际存在的编号。
6. citation_ids 只填写真正支持答案的来源。
7. 不要为了完整而引用所有来源。
8. 如果某个来源与最终答案无关，不要引用它。

知识库上下文：

{context}
""",
        ),
        (
            "human",
            """
用户问题：

{question}
""",
        ),
    ]
)
