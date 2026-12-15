"""Step 7.2 HTTP 入口：非中断路径 + 审批两段式。

两段式的必要性：interrupt 让 invoke 提前返回，state 存进 checkpointer。
HTTP 不能一直占着连接等人点批准，所以拆成
  POST /chat                    → 202，告诉你"挂起了，去批"
  POST /chat/{id}/approval      → 200，带着决定恢复执行
"""

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal, cast, AsyncIterator

from fastapi import FastAPI, Header, Request, Response, Depends
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from langchain_core.messages import HumanMessage
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, Field
from langgraph.graph.state import CompiledStateGraph

from api.errors import ApiError, ErrorCode
from api.auth import Principal, init_auth, require_principal
from graph.state import GraphState
from graph.workflow import create_workflow
from observability.logging import (
    bind_context,
    configure_logging,
    get_logger,
    new_trace_id,
)
from tools import get_registry
from api.quota import TenantLimiter

configure_logging()
logger = get_logger("api")


# ----------------------------------------------------------------------
# 请求 / 响应
# ----------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    approved: bool
    reason: str = Field(default="", max_length=200)


class ChatResponse(BaseModel):
    thread_id: str
    trace_id: str
    status: Literal["ok", "pending_approval"]
    answer: str | None = None
    citations: list[dict] = Field(default_factory=list)
    approval: dict | None = None
    steps: int = 0
    tokens: int = 0
    latency_ms: int = 0


# ----------------------------------------------------------------------
# 启动：编译一次工作流
# ----------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    keys = init_auth()  # 配置错了这里就炸，好过第一个请求才炸
    flow: CompiledStateGraph = create_workflow()
    app.state.flow = flow
    locks: dict[str, asyncio.Lock] = {}
    app.state.locks = locks
    app.state.limiter = TenantLimiter()

    logger.info("工作流已编译", extra={"tools": len(get_registry()), "api_keys": keys})
    yield


app = FastAPI(title="Enterprise RAG Agent", version="7.1", lifespan=lifespan)


@app.middleware("http")
async def trace_middleware(request: Request, call_next):
    # 客户端可以透传 trace_id 做跨服务串联，没有就新生成
    tid = request.headers.get("X-Trace-ID") or new_trace_id()
    request.state.trace_id = tid

    # 只绑 trace_id：调用方身份要等鉴权之后才知道，
    # 由 require_principal 再 bind tenant/user
    with bind_context(trace_id=tid):
        try:
            response = await call_next(request)
        except Exception as exc:
            root = _root_cause(exc)
            logger.exception("请求未捕获异常: %s", type(root).__name__)
            response = JSONResponse(
                status_code=500,
                content=_error_body(
                    ErrorCode.INTERNAL_ERROR,
                    "服务内部错误，请凭 trace_id 联系支持",
                    tid,
                ),
            )
        response.headers["X-Trace-ID"] = tid
        return response


# ----------------------------------------------------------------------
# 辅助
# ----------------------------------------------------------------------
def _ckpt_key(tenant_id: str, thread_id: str) -> str:
    """checkpointer 的物理键：按租户加命名空间。

    为什么必须拼 tenant_id ——
        thread_id 由客户端提供。租户 A 只要知道租户 B 的 thread_id，
        调 /chat 就能接着读走 B 的整段对话历史（messages、summary 全在里面）。
        拼接后两个租户的同一个 thread_id 落在不同命名空间，互相看不见：
        对方拿到我的 thread_id，只会开出一个空的新会话，而不是接到我的历史后面。
    """
    return f"{tenant_id}:{thread_id}"


def _lock(app: FastAPI, thread_id: str) -> asyncio.Lock:
    locks: dict[str, asyncio.Lock] = app.state.locks
    if thread_id not in locks:
        locks[thread_id] = asyncio.Lock()
    return locks[thread_id]


LOCK_WAIT_S = 5.0


def _lock_wait_s() -> float:
    # 放函数里读，改 .env 后不用重新 import，方便验收时调小
    try:
        return float(os.getenv("API_LOCK_WAIT_S", LOCK_WAIT_S))
    except ValueError:
        return LOCK_WAIT_S


async def require_quota(
    principal: Principal = Depends(require_principal),
) -> AsyncIterator[Principal]:
    """租户配额闸门。先占并发槽，再走 RPM 窗口。

    用 yield 依赖：finally 在响应完成后才跑，
    槽位生命周期正好覆盖整个请求。
    """
    limiter: TenantLimiter = app.state.limiter

    if not limiter.try_acquire(principal.tenant_id):
        raise ApiError(
            ErrorCode.CONCURRENCY_LIMITED,
            f"租户 {principal.tenant_id} 并发请求已达上限，请稍后重试",
            429,
            headers={"Retry-After": "1"},
        )

    try:
        allowed, retry_after = limiter.allow(principal.tenant_id)
    except Exception:
        # 限流器故障 fail-open：它是保护层，不是鉴权层
        logger.warning("限流器异常，已放行", extra={"tenant": principal.tenant_id})
        allowed, retry_after = True, 0.0

    if not allowed:
        limiter.release(principal.tenant_id)
        raise ApiError(
            ErrorCode.RATE_LIMITED,
            f"租户 {principal.tenant_id} 请求过于频繁，请 {int(retry_after) + 1}s 后重试",
            429,
            headers={"Retry-After": str(int(retry_after) + 1)},
        )

    try:
        yield principal
    finally:
        limiter.release(principal.tenant_id)


@asynccontextmanager
async def _hold(app: FastAPI, thread_id: str) -> AsyncIterator[None]:
    """拿 per-thread 锁，最多等 N 秒。

    为什么不再用 if lock.locked(): 409 ──
        locked() 只是瞬时快照；并发时哪怕前一个 50ms 就结束，
        后一个也会被直接打回。改成有限等待：短请求排队成功，长请求才超时。

    为什么不在 flow.invoke 外面套 wait_for ──
        to_thread 里的线程取消不掉。wait_for 超时只是"不再等"，
        线程仍在跑并可能继续写 checkpointer，下一个请求会读到半成品。
        执行时长交给图内部的 AGENT_TIME_BUDGET_MS。
    """
    lock = _lock(app, thread_id)
    try:
        await asyncio.wait_for(lock.acquire(), timeout=_lock_wait_s())
    except TimeoutError:
        raise ApiError(
            ErrorCode.LOCK_TIMEOUT,
            f"会话 {thread_id} 正在处理中，等待超过 {_lock_wait_s():g}s",
            503,
        )
    try:
        yield
    finally:
        lock.release()


def _has_pending(snapshot: StateSnapshot) -> bool:
    """thread 里还有没有等着的 interrupt。没有 pending 就不能 resume。"""
    tasks = snapshot.tasks or ()
    return bool(snapshot.next) and any(task.interrupts for task in tasks)


def _root_cause(exc: BaseException) -> BaseException:
    """BaseHTTPMiddleware 会把异常包进 ExceptionGroup，剥到最里面那层。"""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def _error_body(
    code: ErrorCode | str,
    message: str,
    trace_id: str,
    detail: list | None = None,
) -> dict:
    body: dict = {
        "error": {"code": str(code), "message": message},
        "trace_id": trace_id,
    }
    if detail is not None:
        body["error"]["detail"] = detail
    return body


def _to_response(
    out: dict, thread_id: str, trace_id: str, latency_ms: int, response: Response
) -> ChatResponse:
    if "__interrupt__" in out:
        response.status_code = 202
        interrupts = out["__interrupt__"] or []
        approval = getattr(interrupts[0], "value", {}) if interrupts else {}
        logger.info("请求挂起等待审批", extra={"thread_id": thread_id})
        return ChatResponse(
            thread_id=thread_id,
            trace_id=trace_id,
            status="pending_approval",
            approval=approval,
            steps=int(out.get("step_count") or 0),
            tokens=int(out.get("tokens_used") or 0),
            latency_ms=latency_ms,
        )

    return ChatResponse(
        thread_id=thread_id,
        trace_id=trace_id,
        status="ok",
        answer=str(out.get("answer") or ""),
        citations=list(out.get("citations") or []),
        steps=int(out.get("step_count") or 0),
        tokens=int(out.get("tokens_used") or 0),
        latency_ms=latency_ms,
    )


@app.exception_handler(ApiError)
async def handle_api_error(request: Request, exc: ApiError):
    tid = getattr(request.state, "trace_id", "-")
    logger.warning("业务错误", extra={"code": str(exc.code), "status": exc.status_code})
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_body(exc.code, exc.message, tid),
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def handle_validation(request: Request, exc: RequestValidationError):
    tid = getattr(request.state, "trace_id", "-")
    # 只回 loc/msg/type，不回显 input：里面可能有用户数据
    detail = [
        {
            "loc": list(e.get("loc", [])),
            "msg": e.get("msg", ""),
            "type": e.get("type", ""),
        }
        for e in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content=_error_body(
            ErrorCode.VALIDATION_ERROR, "请求参数校验失败", tid, detail
        ),
    )


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(request: Request, exc: StarletteHTTPException):
    # 兜住路由不存在等框架级 4xx，格式与业务错误保持一致
    tid = getattr(request.state, "trace_id", "-")
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_body("HTTP_ERROR", str(exc.detail), tid),
    )


# ----------------------------------------------------------------------
# 路由
# ----------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    registry = get_registry()
    return {
        "status": "ok",
        "tools": len(registry),
        "tool_names": [spec.name for spec in registry.specs()],
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    request: Request,
    response: Response,
    principal: Principal = Depends(require_quota),
) -> ChatResponse:
    thread_id = req.thread_id or f"th-{uuid.uuid4().hex[:12]}"
    ckpt = _ckpt_key(principal.tenant_id, thread_id)
    trace_id = request.state.trace_id
    config = {"configurable": {"thread_id": ckpt}, "recursion_limit": 40}
    flow = app.state.flow

    async with _hold(app, ckpt):
        snapshot = await asyncio.to_thread(flow.get_state, config)
        if _has_pending(snapshot):
            # 挂起中又发新问题：必须先处理掉那个审批，否则 state 会打架
            raise ApiError(
                ErrorCode.PENDING_APPROVAL,
                f"该会话有待审批的操作，请先调用 POST /chat/{thread_id}/approval",
                409,
            )

        payload = cast(
            GraphState,
            {
                "messages": [HumanMessage(content=req.message)],
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "trace_id": trace_id,
                "node_seq": 0,
            },
        )
        began = time.perf_counter()
        # invoke 是同步阻塞的，必须丢进线程池，否则整个事件循环被卡住
        out: dict[str, Any] = await asyncio.to_thread(flow.invoke, payload, config)
        latency_ms = int((time.perf_counter() - began) * 1000)
        return _to_response(out, thread_id, trace_id, latency_ms, response)


@app.post("/chat/{thread_id}/approval", response_model=ChatResponse)
async def approve(
    thread_id: str,
    req: ApprovalRequest,
    request: Request,
    response: Response,
    principal: Principal = Depends(require_quota),
) -> ChatResponse:
    ckpt = _ckpt_key(principal.tenant_id, thread_id)
    config = {"configurable": {"thread_id": ckpt}, "recursion_limit": 40}
    flow = app.state.flow
    trace_id = request.state.trace_id

    async with _hold(app, ckpt):
        snapshot = await asyncio.to_thread(flow.get_state, config)

        if not snapshot.values:
            raise ApiError(ErrorCode.THREAD_NOT_FOUND, f"会话 {thread_id} 不存在", 404)

        if not _has_pending(snapshot):
            # 幂等的核心：没有挂起的审批，就不能再 resume 一次
            raise ApiError(
                ErrorCode.APPROVAL_NOT_PENDING, "该会话没有待审批的操作", 409
            )

        began = time.perf_counter()
        out: dict[str, Any] = await asyncio.to_thread(
            flow.invoke,
            Command(resume={"approved": req.approved, "reason": req.reason}),
            config,
        )
        latency_ms = int((time.perf_counter() - began) * 1000)
        logger.info(
            "审批已处理",
            extra={"thread_id": thread_id, "approved": req.approved},
        )
        return _to_response(out, thread_id, trace_id, latency_ms, response)


if os.getenv("ENABLE_DEBUG_ENDPOINTS") == "1":

    @app.get("/debug/boom")
    async def debug_boom():
        raise RuntimeError("故意炸一个，用来验证 500 错误契约")

    @app.get("/debug/slow/{thread_id}")
    async def debug_slow(thread_id: str, seconds: float = 3.0):
        """占住 per-thread 锁，用来验证等锁超时。"""
        async with _hold(app, thread_id):
            await asyncio.sleep(seconds)
        return {"thread_id": thread_id, "slept": seconds}
