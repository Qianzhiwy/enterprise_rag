from dataclasses import dataclass

from langchain_core.messages import AnyMessage


@dataclass
class AgentContext:
    """
    提供给 Agent 的完整上下文。

    注意：
    这个对象不是直接发送给 LLM 的字符串。

    它只是不同 Context Source 的结构化容器。
    """

    system_prompt: str
    summary: str
    recent_messages: list[AnyMessage]
    long_term_memories: list[str]
    rewritten_query: str


@dataclass
class ContextPolicy:
    # 是否把对话摘要交给 Agent
    use_summary: bool = True
    # 是否把最近对话交给 Agent
    use_recent_messages: bool = True
    # 是否把长期记忆交给 Agent
    use_long_term_memory: bool = False


def build_agent_context(
    *,
    system_prompt: str,
    summary: str,
    recent_messages: list[AnyMessage],
    long_term_memories: list[str],
    rewritten_query: str,
    policy: ContextPolicy,
) -> AgentContext:

    return AgentContext(
        system_prompt=system_prompt,
        summary=(summary if policy.use_summary else ""),
        recent_messages=(recent_messages if policy.use_recent_messages else []),
        long_term_memories=(long_term_memories if policy.use_long_term_memory else []),
        rewritten_query=rewritten_query,
    )


def render_agent_context(
    context: AgentContext,
) -> str:

    sections = []

    if context.summary:
        sections.append("[CONVERSATION SUMMARY]\n" + context.summary)

    if context.long_term_memories:
        memory_text = "\n".join(f"- {memory}" for memory in context.long_term_memories)

        sections.append("[USER LONG-TERM MEMORY]\n" + memory_text)

    if context.recent_messages:

        recent_text: list[str] = []

        for message in context.recent_messages:

            if message.type == "human":
                recent_text.append(f"用户：{message.content}")

            elif message.type == "ai" and message.content:
                recent_text.append(f"助手：{message.content}")

        if recent_text:
            sections.append("[RECENT CONVERSATION]\n" + "\n".join(recent_text))

    sections.append("[REWRITTEN QUERY]\n" + context.rewritten_query)

    return "\n\n".join(sections)
