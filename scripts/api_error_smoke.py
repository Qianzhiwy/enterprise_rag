"""7.3 错误契约验收：把手工那几条固化成一次跑完。

覆盖：trace 头 / 404 / 422 三种 / 500 契约 / 透传 / 不复用 / 未知路由 / 锁超时。
没开 ENABLE_DEBUG_ENDPOINTS 的项自动 SKIP，不算失败。
"""

import asyncio
import re
import os

import httpx

BASE = "http://127.0.0.1:8000"
TID_RE = re.compile(r"^[0-9a-f]{16}$")
API_KEY = os.getenv("API_KEY", "dev-key-1")
HEADERS = {"X-API-Key": API_KEY}


def check(name: str, ok: bool, extra: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {extra}" if extra else ""))
    return ok


def main() -> None:
    results: list[bool] = []

    with httpx.Client(base_url=BASE, timeout=30.0, headers=HEADERS) as c:
        r = c.get("/health")
        tid = r.headers.get("X-Trace-ID", "")
        results.append(
            check(
                "health 200 + 合法 X-Trace-ID",
                r.status_code == 200 and bool(TID_RE.match(tid)),
                tid,
            )
        )

        r = c.post("/chat/th-nope/approval", json={"approved": True})
        b = r.json()
        results.append(
            check(
                "未知会话 404 THREAD_NOT_FOUND",
                r.status_code == 404
                and b.get("error", {}).get("code") == "THREAD_NOT_FOUND"
                and b.get("trace_id") == r.headers.get("X-Trace-ID"),
                b.get("trace_id", ""),
            )
        )

        for payload, want in (
            ({"approved": "maybe"}, "bool_parsing"),
            ({}, "missing"),
            ({"approved": True, "reason": "x" * 300}, "string_too_long"),
        ):
            r = c.post("/chat/th-x/approval", json=payload)
            b = r.json()
            types = [e.get("type") for e in b.get("error", {}).get("detail", [])]
            results.append(
                check(
                    f"422 {want}",
                    r.status_code == 422
                    and b.get("error", {}).get("code") == "VALIDATION_ERROR"
                    and want in types,
                    str(types),
                )
            )

        r = c.get("/debug/boom")
        if r.status_code == 404:
            print("[SKIP] /debug/boom 未注册（启动时没设 ENABLE_DEBUG_ENDPOINTS=1）")
        else:
            b = r.json()
            results.append(
                check(
                    "500 INTERNAL_ERROR 且不泄露栈",
                    r.status_code == 500
                    and b.get("error", {}).get("code") == "INTERNAL_ERROR"
                    and b.get("trace_id") == r.headers.get("X-Trace-ID")
                    and "Traceback" not in r.text,
                    b.get("trace_id", ""),
                )
            )

        r = c.get("/health", headers={"X-Trace-ID": "abc123def4567890"})
        results.append(
            check("X-Trace-ID 透传", r.headers.get("X-Trace-ID") == "abc123def4567890")
        )

        t1 = c.get("/health").headers.get("X-Trace-ID")
        t2 = c.get("/health").headers.get("X-Trace-ID")
        results.append(
            check(
                "trace_id 不复用", bool(t1) and bool(t2) and t1 != t2, f"{t1} vs {t2}"
            )
        )

        r = c.get("/no/such/route")
        b = r.json()
        results.append(
            check(
                "未知路由 404 统一格式",
                r.status_code == 404 and b.get("error", {}).get("code") == "HTTP_ERROR",
            )
        )
        r = c.post(
            "/chat/th-nope/approval",
            json={"approved": True},
            headers={"X-API-Key": "wrong-key"},
        )
        b = r.json()
        results.append(
            check(
                "401 错误 Key",
                r.status_code == 401
                and b.get("error", {}).get("code") == "UNAUTHORIZED",
            )
        )

        r = c.post(
            "/chat/th-nope/approval",
            json={"approved": True},
            headers={"X-Tenant-ID": "acme"},
        )
        b = r.json()
        results.append(
            check(
                "403 租户不匹配",
                r.status_code == 403
                and b.get("error", {}).get("code") == "TENANT_MISMATCH",
            )
        )

    asyncio.run(check_lock_timeout())

    if not all(results):
        raise SystemExit(1)
    print("\n全部通过")


async def check_lock_timeout() -> None:
    async with httpx.AsyncClient(base_url=BASE, timeout=60.0, headers=HEADERS) as c:
        paths = (await c.get("/openapi.json")).json().get("paths", {})
        if "/debug/slow/{thread_id}" not in paths:
            print("[SKIP] 锁超时：/debug/slow 未注册")
            return

        tid = "th-lock-00000000"
        slow = asyncio.create_task(c.get(f"/debug/slow/{tid}", params={"seconds": 6}))
        await asyncio.sleep(0.3)  # 让慢请求先抢到锁
        r = await c.post(f"/chat/{tid}/approval", json={"approved": True})
        b = r.json()
        ok = r.status_code == 503 and b.get("error", {}).get("code") == "LOCK_TIMEOUT"
        print(f"[{'PASS' if ok else 'FAIL'}] 锁超时 503 LOCK_TIMEOUT  {r.status_code}")
        await slow


if __name__ == "__main__":
    main()
