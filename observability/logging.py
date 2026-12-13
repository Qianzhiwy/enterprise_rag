"""
结构化日志 + 请求上下文（trace_id / tenant_id / user_id）。

为什么需要这一层：
    print() 只能给人看，机器读不了，也串不起一次请求。
    企业里排查一次「用户提问 → 改写 → 检索 → 调模型 → 回答」，
    必须靠一个贯穿全链路的 trace_id 把所有日志串起来。

实现方式：
    Python 的 contextvars 是「同一线程/协程内全局可见、但随任务隔离」的变量，
    正适合存放 trace_id。图节点入口 set 一次，之后任何下游模块
    （包括 LLMGateway、工具层）都能直接读到，不需要一层层传参。
"""

from contextlib import contextmanager
import contextvars
from datetime import datetime, timezone
import io
import json
import logging
import os
import sys
from typing import Iterator
import uuid
from observability.redact import redact_text

# ------------------------------------------------------------------
# 上下文变量（在线程/协程内隐式传递）
# ------------------------------------------------------------------
_trace_id = contextvars.ContextVar("trace_id", default="-")
_tenant_id = contextvars.ContextVar("tenant_id", default="-")
_user_id = contextvars.ContextVar("user_id", default="-")
_node_seq = contextvars.ContextVar("node_seq", default=None)

# logging.LogRecord 自带字段，序列化时要排除，否则日志里全是噪音
_RESERVED_ATTRS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
    "message",
    "asctime",
}


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def current_trace_id() -> str:
    return _trace_id.get()


def current_tenant_id() -> str:
    return _tenant_id.get()


def current_user_id() -> str:
    return _user_id.get()


def current_node_seq() -> int | None:
    return _node_seq.get()


@contextmanager
def bind_context(
    trace_id=None, tenant_id=None, user_id=None, node_seq=None
) -> Iterator[str]:
    tid = trace_id or new_trace_id()
    tokens: list[contextvars.Token] = [_trace_id.set(tid)]

    if tenant_id is not None:
        tokens.append(_tenant_id.set(tenant_id))
    if user_id is not None:
        tokens.append(_user_id.set(user_id))
    if node_seq is not None:
        tokens.append(_node_seq.set(node_seq))

    try:
        yield tid
    finally:
        for token in reversed(tokens):
            token.var.reset(token)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord):
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_text(record.getMessage()),
            "trace_id": current_trace_id(),
            "tenant_id": current_tenant_id(),
            "user_id": current_user_id(),
            "node_seq": current_node_seq(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED_ATTRS and not key.startswith("_"):
                payload[key] = redact_text(value) if isinstance(value, str) else value

        if record.exc_info:
            payload["exc"] = redact_text(self.formatException(record.exc_info))

        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str | None = None) -> None:
    root = logging.getLogger()
    if getattr(root, "_enterprise_configured", False):
        return

    try:
        _reconfigure = getattr(sys.stdout, "reconfigure", None)
        if callable(_reconfigure):
            _reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    for handler in root.handlers:
        try:
            handler.close()
        except Exception:
            pass
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel((level or os.getenv("LOG_LEVEL", "INFO")).upper())
    root._enterprise_configured = True  # type: ignore
    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "openai",
        "urllib3",
        "langchain_openai.chat_models._client_utils",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)


def trace_node(fn):
    def wrapper(state, *args, **kwargs):
        tid = state.get("trace_id") or new_trace_id()
        seq = int(state.get("node_seq") or 0) + 1
        with bind_context(
            trace_id=tid,
            tenant_id=state.get("tenant_id") or "default",
            user_id=state.get("user_id") or "-",
            node_seq=seq,
        ):
            result = fn(state, *args, **kwargs)

        patch = dict(result) if isinstance(result, dict) else {}
        patch.setdefault("node_seq", seq)
        if not state.get("trace_id"):
            patch.setdefault("trace_id", tid)
        return patch

    wrapper.__name__ = getattr(fn, "__name__", "trace_node")
    return wrapper


# if __name__ == "__main__":

#     with bind_context(trace_id="A"):
#         print(current_trace_id())  # A
#         with bind_context(trace_id="B"):
#             print(current_trace_id())  # B
#         print(current_trace_id())  # 必须回到 A
#     print(current_trace_id())  # 必须回到 "-"
