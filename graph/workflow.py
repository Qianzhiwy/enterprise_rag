from langgraph.graph import END, START, StateGraph

from graph.agent_loop import (
    AGENT_MAX_STEPS,
    agent_node,
    approval_node,
    build_memory_block,
    finalize_node,
    route_after_agent,
    tools_node,
)

from graph.checkpointer import create_checkpointer
from graph.nodes import (
    extract_long_term_memory,
    update_conversation_summary,
    rewrite_query,
    retrieve_long_term_memory,
)

from graph.state import GraphState
from observability.logging import trace_node


def create_workflow():

    builder = StateGraph(GraphState)

    # ==============================
    # 公共前缀：记忆抽取 → 摘要 → 改写 → 记忆召回
    # ==============================

    builder.add_node(
        "extract_long_term_memory",
        trace_node(extract_long_term_memory),
    )

    builder.add_node(
        "update_summary",
        trace_node(update_conversation_summary),
    )

    builder.add_node(
        "rewrite_query",
        trace_node(rewrite_query),
    )

    builder.add_node(
        "retrieve_long_term_memory",
        trace_node(retrieve_long_term_memory),
    )

    # ==============================
    # START
    # ==============================

    builder.add_edge(
        START,
        "extract_long_term_memory",
    )

    builder.add_edge(
        "extract_long_term_memory",
        "update_summary",
    )
    builder.add_edge(
        "update_summary",
        "rewrite_query",
    )

    builder.add_edge(
        "rewrite_query",
        "retrieve_long_term_memory",
    )

    builder.add_node("build_context", trace_node(build_memory_block))
    builder.add_node("agent", trace_node(agent_node))
    builder.add_node("tools", trace_node(tools_node))
    builder.add_node("approval", trace_node(approval_node))
    builder.add_node("finalize", trace_node(finalize_node))

    builder.add_edge("retrieve_long_term_memory", "build_context")
    builder.add_edge("build_context", "agent")

    # 路由函数不包 trace_node：它必须原样返回下一个节点名
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"approval": "approval", "tools": "tools", "finalize": "finalize"},
    )
    builder.add_edge("approval", "tools")
    builder.add_edge("tools", "agent")
    builder.add_edge("finalize", END)

    checkpointer = create_checkpointer()

    return builder.compile(checkpointer=checkpointer)
