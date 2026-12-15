from llm.gateway import get_gateway

from graph.state import GraphState

from memory.context import split_messages, should_update_summary
from memory.summary import format_messages, update_summary
from memory.long_term import get_user_memories
from memory.extractor import extract_memories
from memory.retriever import retrieve_memories
from memory.manager import apply_memory_actions, decide_memory_actions

rewrite_model = get_gateway()


def retrieve_long_term_memory(
    state: GraphState,
) -> dict:

    tenant_id = state["tenant_id"]
    user_id = state["user_id"]

    query = state.get(
        "rewritten_query",
        "",
    )

    if not query:
        return {"long_term_memories": []}

    memories = retrieve_memories(
        tenant_id=tenant_id,
        user_id=user_id,
        query=query,
        max_memories=5,
    )

    return {"long_term_memories": memories}


def extract_long_term_memory(
    state: GraphState,
) -> dict:

    messages = state["messages"]

    if not messages:
        return {}

    latest_message = messages[-1]

    if latest_message.type != "human":
        return {}

    user_message = str(latest_message.content)

    tenant_id = state["tenant_id"]
    user_id = state["user_id"]

    extraction_result = extract_memories(user_message)

    if not extraction_result.memories:
        return {}

    existing_memories = get_user_memories(tenant_id=tenant_id, user_id=user_id)

    action_result = decide_memory_actions(
        existing_memories=existing_memories,
        new_memories=extraction_result.memories,
    )

    apply_memory_actions(
        tenant_id=tenant_id,
        user_id=user_id,
        actions=action_result,
    )

    return {}


def update_conversation_summary(
    state: GraphState,
) -> dict:

    messages = state["messages"]

    summary = state.get(
        "summary",
        "",
    )

    summary_message_count = state.get(
        "summary_message_count",
        0,
    )

    if not should_update_summary(
        messages=messages,
        summary_message_count=summary_message_count,
    ):
        return {
            "summary": summary,
            "summary_message_count": (summary_message_count),
        }

    _, recent_messages = split_messages(
        messages,
        max_turns=2,
    )

    recent_start = len(messages) - len(recent_messages)

    new_summary_messages = messages[summary_message_count:recent_start]

    if not new_summary_messages:
        return {
            "summary": summary,
            "summary_message_count": summary_message_count,
        }

    new_summary = update_summary(
        existing_summary=summary,
        new_messages=new_summary_messages,
    )

    return {
        "summary": new_summary,
        "summary_message_count": recent_start,
    }


def get_latest_question(
    state: GraphState,
) -> str:

    messages = state["messages"]

    for message in reversed(messages):
        if message.type == "human":
            return str(message.content)

    raise ValueError("GraphState 中没有找到用户消息")


def rewrite_query(
    state: GraphState,
) -> dict:

    messages = state["messages"]

    summary = state.get(
        "summary",
        "",
    )

    long_term_memories = state.get(
        "long_term_memories",
        [],
    )

    _, recent_messages = split_messages(
        messages,
        max_turns=2,
    )

    recent_conversation = format_messages(recent_messages)

    current_question = str(messages[-1].content)

    prompt = f"""
你是一个企业知识库查询改写器。

你的任务是根据：

1. 长期用户记忆
2. 对话摘要
3. 最近对话
4. 当前用户问题

将当前问题改写成一个
可以独立进行知识库检索的问题。

注意：

长期记忆主要用于理解用户背景和偏好，
不要把与当前问题无关的长期记忆强行加入查询。

不要回答用户问题。

只返回改写后的问题。

长期用户记忆：

{long_term_memories}

对话摘要：

{summary}

最近对话：

{recent_conversation}

当前问题：

{current_question}
"""

    response = rewrite_model.chat(
        prompt,
        profile="fast",
        tags={"stage": "rewrite_query"},
    )

    return {"rewritten_query": response.content}
