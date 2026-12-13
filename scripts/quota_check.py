"""8.6 配额验收。

需要服务端用低阈值启动：
    $env:API_RPM_LIMIT="5"; $env:API_CONCURRENCY_LIMIT="2"
    uvicorn api.main:app --port 8000

用法：
    python -m scripts.quota_check --mode rpm
    python -m scripts.quota_check --mode concurrency
"""

import argparse
import concurrent.futures
import os
import uuid

import httpx

BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")
HEADERS = {"X-API-Key": os.getenv("API_KEY", "dev-key-1")}
OTHER = {"X-API-Key": "dev-key-2"}  # acme 租户


def ask(client: httpx.Client, headers: dict, tag: str) -> httpx.Response:
    return client.post(
        "/chat",
        json={"message": f"航班的行李额度是多少？{tag}"},
        headers=headers,
        timeout=90.0,
    )


def check_rpm(rpm: int) -> int:
    failed = 0
    tag = uuid.uuid4().hex[:6]
    with httpx.Client(base_url=BASE) as client:
        codes = []
        retry_header = None
        for i in range(rpm + 3):
            r = ask(client, HEADERS, f"{tag}-{i}")
            codes.append(r.status_code)
            if r.status_code == 429 and retry_header is None:
                retry_header = r.headers.get("Retry-After")

        ok_count = sum(1 for c in codes if c != 429)
        limited = sum(1 for c in codes if c == 429)
        print(f"码序列={codes}")
        print(f"放行={ok_count} 拒绝={limited}")

        if ok_count != rpm:
            print(f"[FAIL] 期望放行 {rpm}，实际 {ok_count}")
            failed += 1
        else:
            print("[PASS] 放行数量正确")

        if limited >= 3:
            print("[PASS] 超限请求被 429")
        else:
            print(f"[FAIL] 期望至少 3 个 429，实际 {limited}")
            failed += 1

        if retry_header:
            print(f"[PASS] Retry-After={retry_header}")
        else:
            print("[FAIL] 429 缺少 Retry-After")
            failed += 1

        # 租户隔离：另一个租户不应被 demo 打满影响
        diff = client.post(
            "/chat", json={"message": "你好，介绍一下服务"}, headers=OTHER, timeout=90.0
        )
        if diff.status_code != 429:
            print(f"[PASS] 其他租户不受影响（{diff.status_code}）")
        else:
            print("[FAIL] 其他租户被误伤")
            failed += 1

    return failed


def check_concurrency(limit: int) -> int:
    tag = uuid.uuid4().hex[:6]
    with httpx.Client(base_url=BASE) as client:

        def one(i: int) -> int:
            return ask(client, HEADERS, f"{tag}-c{i}").status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=limit + 2) as pool:
            codes = list(pool.map(one, range(limit + 2)))

        limited = sum(1 for c in codes if c == 429)
        print(f"码序列={codes}")
        if limited >= 2:
            print(f"[PASS] 并发超限被拒 {limited} 个")
            return 0
        print(f"[FAIL] 期望至少 2 个 429，实际 {limited}")
        return 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["rpm", "concurrency"], required=True)
    parser.add_argument("--rpm", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    failed = (
        check_rpm(args.rpm)
        if args.mode == "rpm"
        else check_concurrency(args.concurrency)
    )
    if failed:
        raise SystemExit(f"{failed} 项失败")
    print("\n全部通过")


if __name__ == "__main__":
    main()
