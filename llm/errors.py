"""
统一的模型调用错误码。

为什么要有它：
    上游（用户、前端、监控）关心的不是 "openai.APIStatusError"，
    而是 "到底是超时、限流、还是鉴权失败"。错误码统一之后，
    降级策略、告警规则、审计报表才能写得干净。
"""

from enum import Enum


class LLMErrorCode(str, Enum):
    TIMEOUT = "timeout"              # 请求超时 → 可重试
    RATE_LIMIT = "rate_limit"        # 限流 → 可重试（退避）
    CONNECTION = "connection"        # 网络/连接失败 → 可重试
    UPSTREAM = "upstream"            # 上游 5xx / 未知异常 → 可重试
    AUTH = "auth"                    # 鉴权失败 → 重试无意义，直接降级或报错
    BAD_REQUEST = "bad_request"      # 参数/模型不存在 → 重试无意义
    OUTPUT_PARSE = "output_parse"    # 结构化输出解析失败
    RETRIES_EXHAUSTED = "retries_exhausted"  # 重试用尽且无兜底
    NOT_CONFIGURED = "not_configured"        # profile 未配置


class LLMError(Exception):
    def __init__(
        self,
        code: LLMErrorCode,
        message: str,
        *,
        profile: str = "",
        model: str = "",
        retryable: bool = False,
        attempts: int = 1,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.profile = profile
        self.model = model
        self.retryable = retryable
        self.attempts = attempts
        self.status_code = status_code

    def __str__(self) -> str:
        return f"[{self.code.value}] {self.message} (profile={self.profile}, attempts={self.attempts})"


RETRYABLE_CODES = {
    LLMErrorCode.TIMEOUT,
    LLMErrorCode.RATE_LIMIT,
    LLMErrorCode.CONNECTION,
    LLMErrorCode.UPSTREAM,
}


def classify_exception(exc: BaseException) -> tuple[LLMErrorCode, bool, int | None]:
    """
    把各家 SDK 的异常归类成统一错误码。返回 (code, retryable, status_code)。
    这里既处理 openai SDK 的异常，也兜住 httpx 的超时/连接错误。
    """
    # --- httpx 层（openai SDK 底层就是 httpx） ---
    try:
        import httpx

        if isinstance(exc, httpx.TimeoutException):
            return LLMErrorCode.TIMEOUT, True, None
        if isinstance(exc, (httpx.ConnectError, httpx.NetworkError)):
            return LLMErrorCode.CONNECTION, True, None
    except Exception:
        pass

    # --- openai SDK 层 ---
    try:
        import openai

        if isinstance(exc, openai.APITimeoutError):
            return LLMErrorCode.TIMEOUT, True, None
        if isinstance(exc, openai.RateLimitError):
            return LLMErrorCode.RATE_LIMIT, True, getattr(exc, "status_code", 429)
        if isinstance(exc, openai.APIConnectionError):
            return LLMErrorCode.CONNECTION, True, None
        if isinstance(exc, openai.AuthenticationError):
            return LLMErrorCode.AUTH, False, 401
        if isinstance(exc, openai.PermissionDeniedError):
            return LLMErrorCode.AUTH, False, 403
        if isinstance(exc, openai.NotFoundError):
            return LLMErrorCode.BAD_REQUEST, False, 404
        if isinstance(exc, openai.BadRequestError):
            return LLMErrorCode.BAD_REQUEST, False, 400
        if isinstance(exc, openai.InternalServerError):
            return LLMErrorCode.UPSTREAM, True, 500
    except Exception:
        pass

    # --- 兜底：Python 内置 TimeoutError ---
    if isinstance(exc, TimeoutError):
        return LLMErrorCode.TIMEOUT, True, None

    return LLMErrorCode.UPSTREAM, True, None
