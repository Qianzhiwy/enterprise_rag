"""
审计日志：把「谁、在什么 trace 下、调了什么东西、花了多少、成没成功」落盘。

设计原则（很重要，面试也能讲）：
    审计是旁路，不是主链路。审计写失败绝不能让用户请求失败。
    所以这里两个 sink：
      1) JSONL 文件 —— 永远可写，作为兜底；
      2) Postgres 表 —— 结构化可查询，连不上就自动降级、只记一条告警，不抛异常。
"""

import json
import logging
import os
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import atexit
from observability.redact import redact_obj, redact_text

from observability.logging import (
    current_tenant_id,
    current_trace_id,
    current_user_id,
    current_node_seq,
)

logger = logging.getLogger("audit")


def redact(text: str | None, limit: int = 400) -> str:
    """脱敏 + 截断，用于记录 prompt / 回答预览。"""
    return redact_text(text)[:limit]


@dataclass
class AuditEvent:
    kind: str  # llm_call | tool_call | graph_step | retrieval
    name: str  # profile 名 / 工具名 / 节点名
    status: str = "ok"  # ok | error | degraded | forbidden
    trace_id: str = ""
    tenant_id: str = ""
    user_id: str = ""
    model: str = ""
    error_code: str = ""
    latency_ms: int = 0
    attempts: int = 1
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    payload: dict[str, Any] = field(default_factory=dict)
    ts: str = ""


class JsonlSink:
    """把审计事件追加写入 logs/audit.jsonl（每行一个 JSON）。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: AuditEvent) -> None:
        line = json.dumps(asdict(event), ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


class PostgresSink:
    """
    写入 audit_log 表。连不上就整体降级（available=False），后续不再尝试，
    避免每次请求都去等一个必然失败的超时。
    """

    CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS audit_log (
        id          BIGSERIAL PRIMARY KEY,
        ts          TIMESTAMPTZ NOT NULL,
        trace_id    TEXT NOT NULL,
        kind        TEXT NOT NULL,
        tenant_id   TEXT,
        user_id     TEXT,
        name        TEXT,
        model       TEXT,
        status      TEXT NOT NULL,
        error_code  TEXT,
        latency_ms  INTEGER,
        attempts    INTEGER,
        tokens_in   INTEGER,
        tokens_out  INTEGER,
        cost_usd    NUMERIC(14, 6),
        payload     JSONB
    );
    CREATE INDEX IF NOT EXISTS idx_audit_log_trace ON audit_log (trace_id);
    CREATE INDEX IF NOT EXISTS idx_audit_log_ts ON audit_log (ts DESC);
    """

    INSERT_SQL = """
    INSERT INTO audit_log (
        ts, trace_id, kind, tenant_id, user_id, name, model, status,
        error_code, latency_ms, attempts, tokens_in, tokens_out, cost_usd, payload
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    def __init__(self, conninfo: str) -> None:
        self.conninfo = conninfo
        self.available: bool | None = None  # None=未探测, True/False=探测结果
        self._lock = threading.Lock()
        self._pool: Any = None

    def _ensure(self) -> bool:
        if self.available is False:
            return False
        if self.available is True:
            return True
        with self._lock:
            if self.available is not None:
                return self.available
            try:
                from psycopg_pool import ConnectionPool

                pool = ConnectionPool(
                    conninfo=self.conninfo,
                    min_size=1,
                    max_size=4,
                    timeout=2,
                    kwargs={"autocommit": True},
                    open=True,
                )
                with pool.connection() as conn:
                    conn.execute(self.CREATE_TABLE_SQL)
                self._pool = pool
                atexit.register(pool.close)
                self.available = True
                logger.info("audit sink 已启用：Postgres audit_log")
            except Exception as exc:  # 数据库不可用属于预期情况
                self.available = False
                logger.warning(
                    "audit sink 降级为仅文件：Postgres 不可用",
                    extra={"error": f"{type(exc).__name__}: {exc}"[:200]},
                )
            return self.available

    def write(self, event: AuditEvent) -> None:
        if not self._ensure():
            return
        try:
            from psycopg.types.json import Jsonb

            with self._pool.connection() as conn:
                conn.execute(
                    self.INSERT_SQL,
                    (
                        event.ts,
                        event.trace_id,
                        event.kind,
                        event.tenant_id,
                        event.user_id,
                        event.name,
                        event.model,
                        event.status,
                        event.error_code,
                        event.latency_ms,
                        event.attempts,
                        event.tokens_in,
                        event.tokens_out,
                        event.cost_usd,
                        Jsonb(event.payload),
                    ),
                )
        except Exception as exc:
            # 写失败不影响主流程；只告警一次，避免刷屏
            logger.warning(
                "audit 写 Postgres 失败，事件仅保留在 JSONL",
                extra={"error": f"{type(exc).__name__}: {exc}"[:200]},
            )
            self.available = False


class AuditLogger:
    """统一审计入口。业务代码只调用 record / record_llm / record_tool。"""

    def __init__(self, sinks: list[Any]) -> None:
        self.sinks = sinks
        self.enabled = os.getenv("AUDIT_ENABLED", "1") != "0"

    def record(self, event: AuditEvent) -> None:
        if not self.enabled:
            return

        event.ts = event.ts or datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        )
        event.trace_id = event.trace_id or current_trace_id()
        event.tenant_id = event.tenant_id or current_tenant_id()
        event.user_id = event.user_id or current_user_id()
        event.payload = redact_obj(event.payload)
        seq = current_node_seq()
        if seq is not None:
            event.payload.setdefault("node_seq", seq)

        for sink in self.sinks:
            try:
                sink.write(event)
            except Exception as exc:  # 审计永远不许抛到业务层
                logger.warning(
                    "audit sink 写入失败",
                    extra={"sink": type(sink).__name__, "error": str(exc)[:200]},
                )

    # -------------------------- 便捷方法 --------------------------

    def record_llm(
        self,
        *,
        profile: str,
        model: str,
        status: str,
        latency_ms: int,
        attempts: int,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        error_code: str = "",
        prompt_preview: str = "",
        response_preview: str = "",
        tags: dict[str, Any] | None = None,
    ) -> None:
        self.record(
            AuditEvent(
                kind="llm_call",
                name=profile,
                model=model,
                status=status,
                latency_ms=latency_ms,
                attempts=attempts,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
                error_code=error_code,
                payload={
                    "prompt": redact(prompt_preview),
                    "response": redact(response_preview),
                    **(tags or {}),
                },
            )
        )

    def record_tool(
        self,
        *,
        tool_name: str,
        status: str,
        latency_ms: int,
        input_preview: str = "",
        error_code: str = "",
        tags: dict[str, Any] | None = None,
    ) -> None:
        self.record(
            AuditEvent(
                kind="tool_call",
                name=tool_name,
                status=status,
                latency_ms=latency_ms,
                error_code=error_code,
                payload={"input": redact(input_preview, 200), **(tags or {})},
            )
        )

    def record_step(
        self,
        *,
        node: str,
        status: str = "ok",
        latency_ms: int = 0,
        tags: dict[str, Any] | None = None,
    ) -> None:
        self.record(
            AuditEvent(
                kind="graph_step",
                name=node,
                status=status,
                latency_ms=latency_ms,
                payload=tags or {},
            )
        )


# ------------------------------------------------------------------
# 默认实例
# ------------------------------------------------------------------
def _build_default_audit_logger() -> AuditLogger:
    from config import POSTGRES_CHECKPOINT_CONNECTION

    project_root = Path(__file__).resolve().parents[1]
    log_dir = Path(os.getenv("AUDIT_LOG_DIR", str(project_root / "logs")))
    sinks: list[Any] = [JsonlSink(log_dir / "audit.jsonl")]

    if os.getenv("AUDIT_DB_ENABLED", "1") != "0":
        sinks.append(PostgresSink(POSTGRES_CHECKPOINT_CONNECTION))

    return AuditLogger(sinks)


DEFAULT_AUDIT = _build_default_audit_logger()
