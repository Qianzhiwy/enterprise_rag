from typing import cast

from llm.gateway import get_gateway

from schemas.memory import (
    MemoryActionResult,
    MemoryItem,
    MemoryExtractionItem,
)

from memory.long_term import (
    add_memory,
    update_memory,
)

MEMORY_MANAGER_PROMPT = """
你是一个企业 AI Agent 的长期记忆管理器。

你的任务是比较：

1. 用户已经存在的长期记忆
2. 从用户最新消息中提取的新记忆

然后决定每条新记忆应该：

- add：新增
- update：更新已有记忆
- ignore：忽略

判断规则：

1. 如果新记忆与已有记忆表达的是同一个事实、
   偏好、目标或约束，但内容发生变化，
   应该 update。

2. 如果新记忆与已有记忆没有冲突，
   且属于一个新的长期信息，
   应该 add。

3. 如果新信息只是当前问题、
   临时信息或者没有长期价值，
   应该 ignore。

4. 如果 update，
   必须填写对应已有 Memory 的 memory_id。

5. add 或 update 时，
   content 应该使用最新、准确、独立的描述。

6. 不要因为两个记忆主题相似，
   就强行认为它们是同一条记忆。

7. 不要删除已有记忆。

已有长期记忆：

{existing_memories}

新提取的记忆：

{new_memories}

请输出 MemoryActionResult。
"""


def decide_memory_actions(
    existing_memories: list[MemoryItem],
    new_memories: list[MemoryExtractionItem],
) -> MemoryActionResult:

    if not new_memories:
        return MemoryActionResult(actions=[])

    existing_text = "\n".join(
        (
            f"- ID: {memory.id}\n"
            f"  Type: {memory.type}\n"
            f"  Content: {memory.content}"
        )
        for memory in existing_memories
    )

    if not existing_text:
        existing_text = "暂无已有长期记忆"

    new_text = "\n".join(
        (f"- Type: {memory.type}\n" f"  Content: {memory.content}")
        for memory in new_memories
    )

    prompt = MEMORY_MANAGER_PROMPT.format(
        existing_memories=existing_text,
        new_memories=new_text,
    )

    result = get_gateway().chat(
        prompt,
        profile="fast",
        structured=MemoryActionResult,
        tags={"stage": "memory_decide"},
    )

    return cast(MemoryActionResult, result.parsed)


def apply_memory_actions(
    tenant_id: str,
    user_id: str,
    actions: MemoryActionResult,
) -> list[MemoryItem]:

    changed_memories = []

    for action in actions.actions:

        if action.action == "add":

            if not action.content:
                continue

            memory = add_memory(
                tenant_id=tenant_id,
                user_id=user_id,
                memory_type=action.type or "other",
                content=action.content,
            )

            changed_memories.append(memory)

        elif action.action == "update":

            if not action.memory_id:
                continue

            if not action.content:
                continue

            memory = update_memory(
                tenant_id=tenant_id,
                user_id=user_id,
                memory_id=action.memory_id,
                content=action.content,
                memory_type=action.type,
            )

            changed_memories.append(memory)

        elif action.action == "ignore":

            continue

    return changed_memories
