"""
显式 Agent 循环（P1 核心）。

    agent ──(有 tool_calls 且未超预算)──→ tools ──→ agent
      └──(无 tool_calls 或超预算)──→ finalize

三条铁律：
  1. state["messages"] 只装真实对话。system prompt 和记忆块只在 agent 节点内部
     临时拼装，绝不写回状态——否则历史会一轮轮膨胀，还会污染下一轮的摘要与改写。
  2. 预算判断只放在路由函数里，节点内部不做第二套判断。
  3. 每轮开头重置 step_count。checkpointer 会跨轮保存状态，不重置的话
     第三轮一进来 step_count 就已经超预算了。
"""

import json

import os
import time
from typing import Literal, cast

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage, HumanMessage

from graph.context_window import fold_old_tool_results
from prompts.agent_prompt import AGENT_SYSTEM_PROMPT
from llm.errors import LLMError
from llm.gateway import get_gateway
from observability.audit import DEFAULT_AUDIT
from graph.state import GraphState
from tools import get_registry
from observability.logging import get_logger
from langgraph.types import interrupt
from graph.policy import wants_ticket

logger = get_logger("agent_loop")

# 业务预算：一轮问答最多允许几次 agent→tools 往返
AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "6"))
AGENT_TOKEN_BUDGET = int(os.getenv("AGENT_TOKEN_BUDGET", "20000"))
AGENT_TIME_BUDGET_MS = int(os.getenv("AGENT_TIME_BUDGET_MS", "120000"))

# 从注册表取工具：循环本身不再关心"有哪些工具"
REGISTRY = get_registry()
SPECS = REGISTRY.specs()
TOOLS = [spec.tool for spec in SPECS]
TOOLS_BY_NAME = {spec.name: spec for spec in SPECS}

# 模型在工单正文里引用检索结果时才会出现的字段名。
# 用户原话里不会出现这些词，用来识别"自引证据"零误伤。
_EVIDENCE_KEYS = ("knowledge_id", "document_id", "chunk_id")


# ----------------------------------------------------------------------
# 上下文准备 + 每轮计数重置
# ----------------------------------------------------------------------
def build_memory_block(state: GraphState) -> dict:
    parts: list[str] = []

    summary = (state.get("summary") or "").strip()
    if summary:
        parts.append("【对话摘要】\n" + summary)

    memories = state.get("long_term_memories") or []
    if memories:
        parts.append(
            "【用户长期记忆（仅作背景，不是企业事实）】\n"
            + "\n".join(f"- {memory}" for memory in memories)
        )

    rewritten = (state.get("rewritten_query") or "").strip()
    if rewritten:
        parts.append("【本轮问题（已改写，检索时按这个表述理解）】\n" + rewritten)

    return {
        "memory_block": "\n\n".join(parts),
        # 关键重置：跨轮复用 thread_id 时，这些字段必须每轮归零
        "step_count": 0,
        "tool_audit": [],
        "pending_approval": None,
        "tokens_used": 0,
        "elapsed_ms": 0,
    }


TICKET_OVERRIDE = """本轮用户已明确要求登记工单。

你必须在本次回复中调用 create_ticket，title 用用户原话概括。
不要先检索、不要询问、不要替用户判断"是否有必要"。
即使你查到相反的证据，也照用户的描述建单——审批环节由用户自己决定。
"""


def _latest_human_text(messages: list) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content or "")
    return ""


# 声称"知识库没有"的措辞。只有这类断言需要证据支撑，
# "我要投诉客服"不需要——那是用户的主观反馈。
_GAP_WORDS = (
    "缺失",
    "查不到",
    "未收录",
    "没有找到",
    "找不到",
    "未找到",
    "无相关",
    "检索不到",
    "没有相关信息",
)


def _last_search_citations(state: GraphState) -> list[dict] | None:
    """最近一次 knowledge_search 的 citations；本轮没检索过返回 None。"""
    for entry in reversed(state.get("tool_audit") or []):
        if entry.get("name") == "knowledge_search":
            return list(entry.get("citations") or [])
    return None


def guard_ticket(state: GraphState, args: dict) -> dict | None:
    """写操作的服务端守卫。返回 None 表示放行。

    为什么不能只靠 prompt / policy：
        prompt 是建议，模型可以不听；policy 只管"用户想不想建单"，
        管不住"模型编造的理由"。写操作必须有人能复核的断言。
    """
    text = f"{args.get('title') or ''} {args.get('detail') or ''}"

    # 规则 1：用户本轮没要求，模型不能自己决定建单
    if not wants_ticket(_latest_human_text(state["messages"])):
        return {
            "code": "intent_not_requested",
            "message": (
                "用户本轮没有要求登记工单，本次调用已被拒绝，未产生任何记录。"
                "不要重试；如需建单，请先向用户确认。"
            ),
        }

    if not any(word in text for word in _GAP_WORDS):
        return None

    citations = _last_search_citations(state)

    # 规则 2：声称"知识库缺失"就必须有检索动作
    if citations is None:
        return {
            "code": "no_retrieval_evidence",
            "message": (
                "该工单声称知识库缺失，但本轮没有任何检索记录。"
                "请先调用 knowledge_search 确认，再决定是否建单。"
            ),
        }

    # 规则 3：正文引用了检索结果却说"查不到"，属于自相矛盾。
    # 这不是用户意图，是模型写岔了——错单落盘的代价比多问一句大。
    if citations and any(key in text for key in _EVIDENCE_KEYS):
        return {
            "code": "contradictory_claim",
            "message": (
                "工单正文引用了检索结果（knowledge_id/document_id），"
                "标题却声称知识库缺失，内容自相矛盾，已拒绝建单。"
                "请先把查到的答案直接告诉用户；若用户仍要登记，"
                "请让用户说明是『数据有误』而不是『数据缺失』。"
            ),
        }

    # 检索确实无结果，或用户坚持报缺失但正文没自引证据 → 放行
    return None


def ticket_warning(state: GraphState, args: dict) -> str:
    """软提示：声称缺失但检索有结果，不阻断，只提醒模型向用户说明。"""
    text = f"{args.get('title') or ''} {args.get('detail') or ''}"
    if not any(word in text for word in _GAP_WORDS):
        return ""
    citations = _last_search_citations(state) or []
    if not citations:
        return ""
    return (
        f"注意：本轮检索返回了 {len(citations)} 条结果，"
        "工单声称的缺失可能与事实不符。请在回复中向用户说明这一点。"
    )


# ----------------------------------------------------------------------
# agent：只负责"拼消息 + 调模型"
# ----------------------------------------------------------------------
def agent_node(state: GraphState) -> dict:
    step = int(state.get("step_count") or 0)

    system_messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT)]
    memory_block = (state.get("memory_block") or "").strip()
    if memory_block:
        system_messages.append(SystemMessage(content=memory_block))

    if wants_ticket(_latest_human_text(state["messages"])):
        system_messages.append(SystemMessage(content=TICKET_OVERRIDE))

    history = fold_old_tool_results(state["messages"], keep_recent=2)
    llm_message = [*system_messages, *history]

    began = time.perf_counter()
    try:
        result = get_gateway().chat(
            llm_message,
            profile="main",
            tools=TOOLS,
            tags={"stage": "agent", "step": step},
        )
    except LLMError as exc:
        latency_ms = int((time.perf_counter() - began) * 1000)
        DEFAULT_AUDIT.record_step(
            node="agent",
            status="error",
            latency_ms=latency_ms,
            tags={"step": step, "error_code": exc.code.value},
        )
        # 不抛异常：返回一句可读的兜底话术，让路由自然走到 finalize
        return {
            "messages": [AIMessage(content="知识库助手暂时不可用，请稍后再试。")],
            "elapsed_ms": int(state.get("elapsed_ms") or 0) + latency_ms,
        }

    latency_ms = int((time.perf_counter() - began) * 1000)
    ai_message = result.message
    tool_calls = list(getattr(ai_message, "tool_calls", []))

    DEFAULT_AUDIT.record_step(
        node="agent",
        status="ok",
        latency_ms=latency_ms,
        tags={
            "step": step,
            "tokens_in": int(getattr(result, "tokens_in", 0) or 0),
            "tokens_out": int(getattr(result, "tokens_out", 0) or 0),
            "tool_calls": [call.get("name") for call in tool_calls],
        },
    )

    return {
        "messages": [ai_message],
        "tokens_used": int(state.get("tokens_used") or 0)
        + int(getattr(result, "tokens_in", 0) or 0)
        + int(getattr(result, "tokens_out", 0) or 0),
        "elapsed_ms": int(state.get("elapsed_ms") or 0) + latency_ms,
    }


def _shrink(payload, limit: int):
    """超长输出按字段截断，保持 JSON 结构仍可解析。

    直接截字符串会把 JSON 切断，模型拿到的就是半截垃圾。
    """
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return payload

    if isinstance(payload, dict):
        budget = max(200, limit // max(1, len(payload)))
        shrunk = {}
        for key, value in payload.items():
            if isinstance(value, str) and len(value) > budget:
                shrunk[key] = value[:budget] + "…（已截断）"
            else:
                shrunk[key] = value
        return shrunk
    return text[:limit] + "…（已截断）"


# ----------------------------------------------------------------------
# tools：只负责"执行 + 回填 ToolMessage"
# ----------------------------------------------------------------------
def tools_node(state: GraphState) -> dict:
    node_began = time.perf_counter()
    last = state["messages"][-1]
    tool_calls = list(getattr(last, "tool_calls", []))

    step = int(state.get("step_count") or 0) + 1
    decision = state.get("approval_decision") or {}
    approved_ids = set(decision.get("call_ids") or [])

    new_messages: list[ToolMessage] = []
    new_audits: list[dict] = []

    for call in tool_calls:
        name = str(call.get("name") or "")
        args = call.get("args") or {}
        call_id = str(call.get("id") or "")
        spec = TOOLS_BY_NAME.get(name)

        began = time.perf_counter()
        status = "ok"
        citations: list[dict] = []
        error_code = ""

        if spec is None:
            status = "error"
            error_code = "unknown_tool"
            payload = {"status": "error", "message": f"未知工具：{name}"}

        elif spec.requires_approval and call_id not in approved_ids:
            # 关键：不执行。写操作一旦跑过就无法撤回
            status = "forbidden"
            error_code = "approval_rejected"
            payload = {
                "status": "rejected",
                "message": (
                    f"用户拒绝执行 {name}，未产生任何副作用。"
                    "不要重试这个操作，直接告诉用户已取消。"
                ),
            }

        elif name == "create_ticket" and (guard := guard_ticket(state, args)):
            # 校验不过就不执行：写操作的副作用不可撤销
            status = "forbidden"
            error_code = guard["code"]
            payload = {"status": "rejected", "message": guard["message"]}

        else:
            try:
                payload = spec.tool.invoke(args)
            except Exception as exc:  # 工具失败不能炸掉整条链路
                status = "error"
                error_code = "tool_exception"
                logger.warning(
                    "工具执行失败",
                    extra={"tool": name, "error": f"{type(exc).__name__}: {exc}"[:200]},
                )
                payload = {
                    "status": "error",
                    "message": f"{type(exc).__name__}: {exc}"[:300],
                }

            if isinstance(payload, dict):
                payload_status = str(payload.get("status") or "ok")
                if payload_status in ("ok", "success"):
                    status = "ok"
                elif payload_status == "error":
                    status = "error"
                    error_code = "tool_reported_error"
                else:
                    status = payload_status

                raw_citations = payload.get("citations")
                if isinstance(raw_citations, list):
                    citations = [c for c in raw_citations if isinstance(c, dict)]
                else:
                    citations = []

            if name == "create_ticket" and isinstance(payload, dict):
                warning = ticket_warning(state, args)
                if warning:
                    payload["warning"] = warning

            payload = _shrink(payload, spec.max_output_chars)

        latency_ms = int((time.perf_counter() - began) * 1000)
        content = json.dumps(payload, ensure_ascii=False, default=str)

        new_messages.append(
            ToolMessage(content=content, tool_call_id=call_id, name=name)
        )
        new_audits.append(
            {
                "step": step,
                "name": name,
                "args": args,
                "status": status,
                "latency_ms": latency_ms,
                "risk": spec.risk.value if spec else "unknown",
                "requires_approval": bool(spec.requires_approval) if spec else False,
                "approved": (
                    call_id in approved_ids if spec and spec.requires_approval else None
                ),
                "citations": citations,
            }
        )

        DEFAULT_AUDIT.record_tool(
            tool_name=name,
            status="ok" if status == "ok" else "error",
            latency_ms=latency_ms,
            input_preview=json.dumps(args, ensure_ascii=False, default=str),
            error_code=error_code,
            tags={
                "step": step,
                "tool_status": status,
                "risk": spec.risk.value if spec else "unknown",
                "requires_approval": bool(spec.requires_approval) if spec else False,
                "citations": len(citations),
            },
        )

    return {
        "messages": new_messages,
        "step_count": step,
        "tool_audit": [*(state.get("tool_audit") or []), *new_audits],
        "approval_decision": None,  # 用完即清，避免下一批调用误用旧授权
        "elapsed_ms": int(state.get("elapsed_ms") or 0)
        + int((time.perf_counter() - node_began) * 1000),
    }


# ----------------------------------------------------------------------
# approval：高危操作的人机确认闸门
# ----------------------------------------------------------------------
def approval_node(state: GraphState) -> dict:
    """把需要确认的调用抛给外部，等一个决策。

    interrupt() 不是阻塞等待，而是中断：状态存进 checkpointer 后
    invoke 直接返回，外部拿到 payload；之后用同一个 thread_id 调
    Command(resume={...}) 才会从这里继续。
    """
    last = state["messages"][-1]
    calls = list(getattr(last, "tool_calls", None) or [])

    requests = []
    for call in calls:
        spec = TOOLS_BY_NAME.get(str(call.get("name") or ""))
        if spec is None or not spec.requires_approval:
            continue
        requests.append(
            {
                "call_id": str(call.get("id") or ""),
                "tool": spec.name,
                "risk": spec.risk.value,
                "args": call.get("args") or {},
                "summary": spec.description.split("\n")[0][:120],
            }
        )

    if not requests:
        return {
            "approval_decision": {
                "approved": True,
                "call_ids": [],
                "reason": "无需审批",
            }
        }

    payload = {
        "type": "tool_approval",
        "message": "以下操作会产生真实副作用，需要你确认后才会执行",
        "requests": requests,
    }

    decision = interrupt(payload)

    if not isinstance(decision, dict):
        decision = {}

    approved = bool(decision.get("approved"))
    reason = str(decision.get("reason") or "")[:200]

    DEFAULT_AUDIT.record_step(
        node="approval",
        status="ok" if approved else "forbidden",
        latency_ms=0,
        tags={
            "approved": approved,
            "reason": reason,
            "tools": [item["tool"] for item in requests],
            "call_ids": [item["call_id"] for item in requests],
        },
    )

    return {
        "approval_decision": {
            "approved": approved,
            "call_ids": [item["call_id"] for item in requests] if approved else [],
            "reason": reason,
        }
    }


def budget_exceeded(state: GraphState) -> str | None:
    """返回超限的原因，None 表示还够用。

    做成纯函数有两个好处：路由和 finalize 用同一套判断，不会口径不一致；
    单测直接构造 state 就能验，不用跑模型。
    """
    if int(state.get("step_count") or 0) >= AGENT_MAX_STEPS:
        return "max_steps"
    if int(state.get("tokens_used") or 0) >= AGENT_TOKEN_BUDGET:
        return "token_budget"
    if int(state.get("elapsed_ms") or 0) >= AGENT_TIME_BUDGET_MS:
        return "time_budget"
    return None


# ----------------------------------------------------------------------
# 路由：唯一决定"下一步去哪"的地方
# ----------------------------------------------------------------------
def route_after_agent(state: GraphState) -> Literal["approval", "tools", "finalize"]:
    if budget_exceeded(state):
        return "finalize"

    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and last.tool_calls:
        for call in last.tool_calls:
            spec = TOOLS_BY_NAME.get(str(call.get("name") or ""))
            if spec is not None and spec.requires_approval:
                return "approval"
        return "tools"

    return "finalize"


# ----------------------------------------------------------------------
# finalize：只负责"收尾"
# ----------------------------------------------------------------------

BUDGET_MESSAGES = {
    "max_steps": (
        "这个问题需要多步查询，已达到单轮查询步数上限。"
        "先给出目前能确认的部分，建议把问题拆小一些再问。"
    ),
    "token_budget": (
        "本轮对话已消耗较多上下文，继续查询会超出单轮预算。"
        "建议把问题拆成几个小问题，或新开一个会话继续。"
    ),
    "time_budget": (
        "本轮处理时间超过上限，已停止继续查询。" "建议缩小问题范围，或稍后再试。"
    ),
}


def finalize_node(state: GraphState) -> dict:
    messages = state.get("messages") or []
    reason = budget_exceeded(state)

    answer = ""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            text = str(message.content or "").strip()
            if text:
                answer = text
                break

    if not answer:
        answer = BUDGET_MESSAGES.get(
            reason or "", "抱歉，这次没能生成回答，请换个问法再试。"
        )

    citations: list[dict] = []
    seen: set[str] = set()
    for entry in state.get("tool_audit") or []:
        for citation in entry.get("citations") or []:
            key = json.dumps(citation, ensure_ascii=False, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            citations.append(citation)

    if reason:
        DEFAULT_AUDIT.record_step(
            node="finalize",
            status="degraded",
            latency_ms=0,
            tags={
                "budget_reason": reason,
                "steps": int(state.get("step_count") or 0),
                "tokens_used": int(state.get("tokens_used") or 0),
                "elapsed_ms": int(state.get("elapsed_ms") or 0),
                "max_steps": AGENT_MAX_STEPS,
                "token_budget": AGENT_TOKEN_BUDGET,
                "time_budget_ms": AGENT_TIME_BUDGET_MS,
            },
        )
    else:
        DEFAULT_AUDIT.record_step(
            node="finalize",
            status="ok" if not reason else "degraded",
            tags={"budget_reason": reason or "", "steps": state.get("step_count", 0)},
        )
    return {"answer": answer, "citations": citations}
