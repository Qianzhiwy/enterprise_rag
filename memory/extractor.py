from typing import cast

from llm.gateway import get_gateway

from schemas.memory import (
    MemoryExtractionResult,
)


MEMORY_EXTRACTION_PROMPT = """
你是一个企业 AI Agent 的长期记忆提取器。

你的任务是从用户消息中提取
值得长期保存的用户信息。

长期记忆应该具有跨多个对话仍然有价值的特点。

可以提取：

1. 用户明确表达的长期偏好
2. 用户的稳定个人背景
3. 用户长期目标
4. 用户明确要求长期遵守的约束
5. 其他未来对话可能有价值的稳定信息

不要提取：

1. 一次性的普通问题
2. 当前问题中的临时信息
3. 知识库中的企业事实
4. 普通闲聊
5. 无法确认的信息

例如：

用户：
以后请用中文回答，代码优先给 Python。

应该提取：

- 用户偏好中文回答
- 用户希望代码示例优先使用 Python

用户：
CloudLux 有什么饮料？

应该返回：

memories = []

要求：

1. 只提取用户明确表达的信息。
2. 不要推测用户没有明确表达的事实。
3. 一条消息可以提取多个记忆。
4. 如果没有值得保存的信息，返回空列表。
5. memory content 要简洁、独立、可长期使用。
"""


def extract_memories(
    user_message: str,
) -> MemoryExtractionResult:

    prompt = MEMORY_EXTRACTION_PROMPT + "\n\n用户消息：\n" + user_message

    # 记忆抽取属于轻任务，走 fast profile：超时更短，失败也不该拖垮主回答
    result = get_gateway().chat(
        prompt,
        profile="fast",
        structured=MemoryExtractionResult,
        tags={"stage": "memory_extract"},
    )

    return cast(MemoryExtractionResult, result.parsed)
