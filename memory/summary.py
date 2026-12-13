from langchain_core.messages import AnyMessage

from llm.gateway import get_gateway


SUMMARY_PROMPT = """
你是一个企业 AI Agent 的对话记忆整理器。

你需要维护一份持续更新的对话摘要。

已有摘要：

{existing_summary}

新的历史消息：

{new_history}

请将已有摘要和新的历史消息合并，
生成一份新的、准确且简洁的摘要。

摘要需要保留：

1. 用户明确表达的需求
2. 已经讨论过的重要主题
3. 对话中已经确认的重要事实
4. 后续问题可能依赖的上下文
5. 重要的指代关系，例如“它”“这个”“那个”指什么

要求：

1. 不要编造历史中不存在的信息。
2. 不要回答用户的问题。
3. 删除已经没有价值的闲聊。
4. 保留后续对话可能需要的信息。
5. 如果已有摘要和新消息存在冲突，
   以新的消息为准。

只输出新的摘要。
"""


def format_messages(
    messages: list[AnyMessage],
) -> str:

    parts = []

    for message in messages:

        if message.type == "human":
            parts.append(f"用户：{message.content}")

        elif message.type == "ai" and message.content:
            parts.append(f"助手：{message.content}")

    return "\n".join(parts)


def update_summary(
    existing_summary: str,
    new_messages: list[AnyMessage],
) -> str:

    if not new_messages:
        return existing_summary

    new_history = format_messages(
        new_messages,
    )

    prompt = SUMMARY_PROMPT.format(
        existing_summary=existing_summary or "暂无",
        new_history=new_history,
    )

    response = get_gateway().chat(
        prompt,
        profile="fast",
        tags={"stage": "summary"},
    )

    return response.content
