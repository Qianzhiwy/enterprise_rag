"""企业知识库 MCP server（stdio）。

设计要点：
1. 复用 tools/registry.py 的 5 个工具，不重写任何业务逻辑；
2. 租户由进程环境变量决定 —— 一租户一进程，靠进程边界隔离，
   比在 SQL 里加 WHERE tenant_id 更难出错；
3. 写操作默认不暴露：MCP 没有审批门禁，直接暴露 create_ticket
   等于把"用户点确认"这层拿掉了，必须显式 MCP_ENABLE_WRITE=1 才开；
4. 每次调用注入 trace_id，审计和主服务落在同一张 audit 表里，可串联。
"""

import json
import os
import time
import uuid
import contextvars

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from mcp.server.mcpserver import MCPServer

from observability.audit import DEFAULT_AUDIT
from observability.logging import bind_context
from observability.redact import redact_obj
from tools import get_registry

TENANT_ID = os.getenv("MCP_TENANT_ID", "demo")
USER_ID = os.getenv("MCP_USER_ID", "mcp-client")

server = MCPServer("enterprise-rag")


def _shrink(payload, limit: int):
    """和 graph/agent_loop.py 里那份保持一致的截断策略。

    dict 按字段均分预算，非 dict 直接切尾。按字段截能保住
    status / citations / document_id 这些关键字段不被切碎。
    """
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return payload

    if not isinstance(payload, dict):
        return text[:limit] + "…（已截断）"

    budget = max(200, limit // max(1, len(payload)))
    shrunk = {}
    for key, value in payload.items():
        if isinstance(value, str) and len(value) > budget:
            shrunk[key] = value[:budget] + "…（已截断）"
        else:
            shrunk[key] = value
    return shrunk


def _invoke(name: str, args: dict) -> str:
    """统一出口：超时 + 截断 + 脱敏 + 审计，四件事和 tools_node 对齐。

    为什么必须对齐：
        同一套工具，HTTP 入口有护栏、MCP 入口没有，
        等于开了一个绕过所有安全策略的后门。
    """
    spec = get_registry().get(name)
    trace_id = f"mcp-{uuid.uuid4().hex[:12]}"
    began = time.perf_counter()
    status, error_code = "ok", ""

    with bind_context(trace_id=trace_id, tenant_id=TENANT_ID, user_id=USER_ID):
        try:
            # ContextVar 不跨线程，必须 copy 当前上下文再提交
            ctx = contextvars.copy_context()
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(ctx.run, spec.tool.invoke, args).result(
                    timeout=spec.timeout_s
                )
        except FutureTimeout:
            status, error_code = "error", "timeout"
            result = {
                "status": "error",
                "message": f"工具 {name} 执行超时（>{spec.timeout_s:g}s）",
            }
        except Exception as exc:
            status, error_code = "error", "tool_exception"
            result = {
                "status": "error",
                "message": f"{type(exc).__name__}: {exc}"[:300],
            }

        latency_ms = int((time.perf_counter() - began) * 1000)

        # 先截断再脱敏
        result = _shrink(result, spec.max_output_chars)
        result = redact_obj(result)

        DEFAULT_AUDIT.record_tool(
            tool_name=name,
            status="ok" if status == "ok" else "error",
            latency_ms=latency_ms,
            input_preview=json.dumps(args, ensure_ascii=False, default=str),
            error_code=error_code,
            tags={
                "entry": "mcp",
                "risk": spec.risk.value,
                "requires_approval": spec.requires_approval,
            },
        )

    return json.dumps(result, ensure_ascii=False, default=str)


@server.tool()
def knowledge_search(query: str) -> str:
    """查询 CloudWay 企业知识库。

    返回带 document_id / chunk_id 的可引用片段。
    query 用一句自然语言描述要查的事实，不要堆关键词。
    """
    return _invoke("knowledge_search", {"query": query})


@server.tool()
def get_document(document_id: str, max_chars: int = 1500) -> str:
    """按 document_id 读取文档正文（按 chunk 顺序拼接）。

    document_id 必须来自 knowledge_search 结果的 citations，不要编造。
    max_chars 最大 12000，需要完整条款时直接传 12000 一次读完。
    """
    return _invoke(
        "get_document",
        {"document_id": document_id, "max_chars": max_chars},
    )


@server.tool()
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """获取指定 IANA 时区的当前日期与时间。"""
    return _invoke("get_current_time", {"timezone": timezone})


@server.tool()
def calculator(expression: str) -> str:
    """计算算术表达式，例如 "(1200 - 350) * 0.8"。

    只支持数字、+ - * / // % ** 与括号。
    """
    return _invoke("calculator", {"expression": expression})


if os.getenv("MCP_ENABLE_WRITE", "0") == "1":

    @server.tool()
    def create_ticket(title: str, detail: str = "", priority: str = "normal") -> str:
        """登记服务工单（写操作）。

        MCP 侧没有审批门禁，仅在可信客户端下开启（MCP_ENABLE_WRITE=1）。
        """
        return _invoke(
            "create_ticket",
            {"title": title, "detail": detail, "priority": priority},
        )


if __name__ == "__main__":
    server.run()  # 默认 stdio
