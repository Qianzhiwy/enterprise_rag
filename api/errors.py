"""HTTP 层错误契约：错误码枚举 + 业务异常。

为什么要有码：
    客户端做分支判断时靠字符串匹配是脆的，文案改一个字就废。
    码是稳定契约，message 给人看，code 给机器看。
"""

from enum import StrEnum


class ErrorCode(StrEnum):
    THREAD_NOT_FOUND = "THREAD_NOT_FOUND"  # 404 会话不存在
    APPROVAL_NOT_PENDING = "APPROVAL_NOT_PENDING"  # 409 没有待审批
    THREAD_BUSY = "THREAD_BUSY"  # 409 会话有请求在处理
    PENDING_APPROVAL = "PENDING_APPROVAL"  # 409 挂起中又发新问题
    VALIDATION_ERROR = "VALIDATION_ERROR"  # 422 参数校验失败
    LOCK_TIMEOUT = "LOCK_TIMEOUT"  # 503 等锁超时（下一步用）
    INTERNAL_ERROR = "INTERNAL_ERROR"  # 500 兜底
    UNAUTHORIZED = "UNAUTHORIZED"  # 401 缺 Key 或 Key 无效
    TENANT_MISMATCH = "TENANT_MISMATCH"  # 403 声称的租户与 Key 不符
    RATE_LIMITED = "RATE_LIMITED"  # 429 租户请求过快
    CONCURRENCY_LIMITED = "CONCURRENCY_LIMITED"  # 429 租户并发超限


class ApiError(Exception):
    """带错误码和状态码的业务异常，由全局 handler 统一转成 JSON。"""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        status_code: int,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.headers = headers or {}
