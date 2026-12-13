"""API Key 鉴权与调用方身份。

为什么不用中间件：
    中间件拿不到路由信息，做不了"哪些端点免鉴权"的细粒度控制。
    /health 要给探针免鉴权，/debug/* 另有开关。
    用 Depends 挂在需要的端点上，控制权留在路由声明处，一眼能看出谁要鉴权。

为什么用 hmac.compare_digest：
    == 在第一个不同字节就返回，理论上可被计时侧信道利用。
    compare_digest 是常数时间比较。本地没人攻击你，但这个习惯带到生产里值钱。

为什么依赖必须是 async def：
    同步 def 依赖会被 FastAPI 丢进线程池执行，contextvars 设在线程里，
    请求所在的 task 读不到 —— 日志里 tenant/user 会一直是 "-"。
"""

import hmac
import os
from dataclasses import dataclass
from typing import AsyncIterator

from fastapi import Header

from api.errors import ApiError, ErrorCode
from observability.logging import bind_context


@dataclass
class Principal:
    """已认证的调用方。key 不要外传，也不要写进日志。"""

    key: str
    tenant_id: str
    user_id: str


def mask(key: str) -> str:
    """日志里只留前 4 位，凭证不进日志。"""
    return key[:4] + "***" if len(key) > 4 else "***"


def _parse_key(raw: str) -> dict[str, Principal]:
    """key:tenant:user,key2:tenant2:user2 → {key: Principal}"""
    table: dict[str, Principal] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise RuntimeError(
                f"API_KEYS 格式错误，应为 key:tenant:user，收到 {item!r}"
            )
        key, tenant, user = (p.strip() for p in parts)
        if not key or not tenant or not user:
            raise RuntimeError(f"API_KEYS 有空字段：{item!r}")
        table[key] = Principal(key=key, tenant_id=tenant, user_id=user)

    if not table:
        raise RuntimeError("API_KEYS 为空，服务拒绝启动")
    return table


_KEYS: dict[str, Principal] | None = None


def _keys() -> dict[str, Principal]:
    global _KEYS
    if _KEYS is None:
        raw = os.getenv("API_KEYS", "")
        if not raw:
            raise RuntimeError("缺少 API_KEYS 环境变量，服务拒绝启动")
        _KEYS = _parse_key(raw)
    return _KEYS


def init_auth() -> int:
    """初始化鉴权模块，返回 key 的数量。启动时调用：配置错了立刻炸，不要等到第一个请求才 500。"""
    return len(_keys())


def _authenticate(provided: str | None) -> Principal:
    # 不区分"没带"和"带错"，统一一句话，防止枚举有效 key
    if not provided:
        raise ApiError(ErrorCode.UNAUTHORIZED, "缺少或无效的 API Key", 401)

    for key, principal in _keys().items():
        if hmac.compare_digest(key, provided):
            return principal

    raise ApiError(ErrorCode.UNAUTHORIZED, "缺少或无效的 API Key", 401)


async def require_principal(
    x_api_key: str | None = Header(None, alias="X-Api-Key"),
    x_tenant_id: str | None = Header(None, alias="X-Tenant-Id"),
) -> AsyncIterator[Principal]:
    """依赖项，返回调用方身份。"""
    principal = _authenticate(x_api_key)

    # header 只能"申请"，不能"宣称"：声称的租户必须和 Key 里的对上
    if x_tenant_id and x_tenant_id != principal.tenant_id:
        raise ApiError(ErrorCode.TENANT_MISMATCH, "租户标识与凭证不匹配", 403)
    # 身份在鉴权之后才确定，所以 tenant/user 在这里绑，
    # 中间件只负责 trace_id
    with bind_context(tenant_id=principal.tenant_id, user_id=principal.user_id):
        yield principal
