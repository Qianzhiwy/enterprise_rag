"""
messages 只允许出现四类：HumanMessage(用户原话)、AIMessage(模型输出)、
ToolMessage(工具结果)、AIMessage(tool_calls)。
禁止写入：SystemMessage、拼接好的上下文文本。
memory_block 是"每轮临时拼装"的，只在 agent 节点内部作为 SystemMessage 使用，
调用结束即丢弃；它绝不进入 messages，所以不会随轮数膨胀。
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class GraphState(TypedDict):
    messages: Annotated[
        list[AnyMessage],
        add_messages,
    ]

    user_id: str

    # 全链路追踪 ID：日志、审计、模型调用都靠它串联
    trace_id: str

    # 租户标识（P1 接入鉴权后由登录态注入，用于数据隔离与审计）
    tenant_id: str

    long_term_memories: list[str]

    summary: str

    summary_message_count: int

    rewritten_query: str

    pre_agent_context: str

    tool_call_count: int

    answer: str

    citations: list[dict]

    step_count: int  # 本轮已执行的 agent→tools 往返次数
    pending_approval: dict | None  # 需要人确认的高危调用
    tool_audit: list[dict]  # 每个工具的调用摘要，finalize 用
    memory_block: (
        str  # 本轮临时注入的记忆块（摘要+长期记忆+改写后的问题），不写回 messages
    )
    approval_decision: (
        dict | None
    )  # {"approved": bool, "call_ids": [...], "reason": str}
    tokens_used: int  # 本轮累计消耗的 token（in + out）
    elapsed_ms: int  # 本轮 agent/tools 节点的累计耗时（不含审批等待）
    node_seq: int  # 单轮内的节点执行序号，供审计回放排序
