import hashlib
import json
import time
import uuid
from datetime import datetime
from pathlib import Path

from langchain.tools import tool
from observability.redact import redact_text

BASE_DIR = Path(__file__).resolve().parent.parent
TICKET_PATH = BASE_DIR / "logs" / "tickets.jsonl"

_DEDUPE_WINDOW_S = 600
_PRIORITIES = {"low", "normal", "high"}


def _dedupe_key(title: str, detail: str) -> str:
    raw = f"{title.strip()}|{detail.strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _find_recent(key: str) -> dict | None:
    """同一份内容在 10 分钟内重复提交，视为同一次请求（重试、模型重复调用）。"""
    if not TICKET_PATH.exists():
        return None

    now = time.time()

    with TICKET_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("dedupe_key") != key:
                continue
            if now - float(record.get("created_epoch") or 0) <= _DEDUPE_WINDOW_S:
                return record

    return None


@tool
def create_ticket(title: str, detail: str = "", priority: str = "normal") -> dict:
    """为用户登记一条服务工单（写操作，会产生真实记录）。

    当用户明确要求"帮我登记/报个问题/提交投诉/建个工单"时使用。
    不要在文字里先征求同意——系统会自动弹出审批确认，由用户决定是否执行。

    title 一句话概括问题（不超过 120 字）；
    detail 补充细节，可留空；
    priority 取 low / normal / high。
    """
    title = redact_text((title or "").strip())
    detail = redact_text((detail or "").strip())
    priority = (priority or "normal").strip().lower()

    if not title:
        return {"status": "error", "message": "title 不能为空"}
    if len(title) > 120:
        return {"status": "error", "message": "title 超过 120 字，请精简"}
    if len(detail) > 2000:
        return {"status": "error", "message": "detail 超过 2000 字，请精简"}
    if priority not in _PRIORITIES:
        priority = "normal"

    key = _dedupe_key(title, detail)
    existing = _find_recent(key)
    if existing:
        return {
            "status": "ok",
            "ticket_id": existing.get("ticket_id"),
            "duplicate": True,
            "message": "相同内容已在 10 分钟内提交过，返回原工单号",
        }

    now = datetime.now()
    record = {
        "ticket_id": f"TCK-{now:%Y%m%d}-{uuid.uuid4().hex[:6].upper()}",
        "created_at": now.isoformat(timespec="seconds"),
        "created_epoch": time.time(),
        "title": title,
        "detail": detail,
        "priority": priority,
        "status": "open",
        "dedupe_key": key,
    }

    TICKET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TICKET_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "status": "ok",
        "ticket_id": record["ticket_id"],
        "created_at": record["created_at"],
        "priority": priority,
        "duplicate": False,
    }
