"""敏感信息脱敏。

为什么独立成层：
    日志、审计、工单三个出口各写一套正则，迟早不一致。
    规则集中在这里，出口只调用 redact_text / redact_obj。

为什么打码而不是整段替换：
    "138****5678" 仍能核对"是不是同一个号码"，
    "[REDACTED]" 会让排查完全失去线索。

为什么用 (?<!\\d) 而不是 \\b：
    中文算 \\w，所以 "手机13812345678" 里 "机" 和 "1" 之间没有单词边界，
    \\b 会导致紧贴中文的号码匹配不到。用负向后顾才稳。
"""

import re
from typing import Any

# --- 顺序：长号码先处理，避免被短规则切碎 ---
_ID_CARD = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])"
    r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
_BANK_CARD = re.compile(r"(?<!\d)\d{16,19}(?!\d)")
_PHONE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9])[A-Za-z0-9._%+-]*@"
    r"([A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)
_SK_KEY = re.compile(r"(?i)(sk-[A-Za-z0-9_-]{4})[A-Za-z0-9_-]{6,}")
_BEARER = re.compile(r"(?i)(bearer\s+)([A-Za-z0-9._\-]{8,})")
_KV_SECRET = re.compile(
    r"(?i)(api[_-]?key|token|password|passwd|secret)"
    r"(\"?\s*[:=]\s*\"?)([^\s\"',}]{6,})"
)
_URL_SECRET = re.compile(r"(?i)([?&](?:token|key|access_token|signature)=)([^&\s]+)")

# 廉价预检：不含这些特征就别跑正则，日志量大时省开销
_MAYBE = re.compile(r"[0-9@]|sk-|bearer|api_key|token|password|secret", re.I)


def _mask_keep(text: str, head: int, tail: int) -> str:
    if len(text) <= head + tail:
        return "*" * len(text)
    return text[:head] + "*" * (len(text) - head - tail) + text[-tail:]


def redact_text(text: str | None) -> str:
    if not text:
        return ""
    value = str(text)
    if not _MAYBE.search(value):
        return value

    value = _ID_CARD.sub(lambda m: _mask_keep(m.group(0), 6, 4), value)
    value = _BANK_CARD.sub(lambda m: _mask_keep(m.group(0), 4, 4), value)
    value = _PHONE.sub(lambda m: f"{m.group(1)}****{m.group(2)}", value)
    value = _EMAIL.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", value)
    value = _SK_KEY.sub(lambda m: f"{m.group(1)}***", value)
    value = _BEARER.sub(lambda m: f"{m.group(1)}***", value)
    value = _KV_SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}***", value)
    value = _URL_SECRET.sub(lambda m: f"{m.group(1)}***", value)

    return value


def redact_obj(value, _depth: int = 0) -> Any:
    """递归脱敏 dict / list / str，用于审计 payload 这类结构化数据。"""
    if _depth > 6:
        return value
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact_obj(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_obj(v, _depth + 1) for v in value]
    return value
