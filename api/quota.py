"""租户级速率与并发配额。

两层解决两个不同问题：
    RPM（滑动窗口）—— 一分钟内总次数，对外的 SLA 上限。
    并发上限       —— 同时在跑的请求数，保护线程池不被单租户占满。

内存态，单实例够用；多副本要换 Redis（INCR+EXPIRE），
调用方接口保持不变。这一点必须明写，否则"限流"会变成虚假的安全感。
"""

import os
import time
from collections import deque

_WINDOW_S = 60.0


def _rpm_limit() -> int:
    try:
        return max(1, int(os.getenv("API_RPM_LIMIT", "60")))
    except ValueError:
        return 60


def _concurrency_limit() -> int:
    try:
        return max(1, int(os.getenv("API_CONCURRENCY_LIMIT", "4")))
    except ValueError:
        return 4


class TenantLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._active: dict[str, int] = {}

    def allow(self, tenant_id: str) -> tuple[bool, float]:
        """滑动窗口。返回 (是否放行, 建议等待秒数)。

        每次调用重读 env，验收时改 API_RPM_LIMIT 不用改代码。
        被拒绝的请求不计数——否则重试会让窗口永远填满，雪崩。
        """
        limit = _rpm_limit()
        now = time.monotonic()
        window = self._hits.setdefault(tenant_id, deque())

        while window and now - window[0] > _WINDOW_S:
            window.popleft()

        if len(window) >= limit:
            return False, max(0.0, _WINDOW_S - (now - window[0]))

        window.append(now)
        return True, 0.0

    def try_acquire(self, tenant_id: str) -> bool:
        limit = _concurrency_limit()
        active = self._active.get(tenant_id, 0)
        if active >= limit:
            return False
        self._active[tenant_id] = active + 1
        return True

    def release(self, tenant_id: str) -> None:
        self._active[tenant_id] = max(0, self._active.get(tenant_id, 0) - 1)
