"""API 冒烟：避开 shell 的引号与编码坑，中文问题也能安全发出去。"""

import httpx
import os

BASE = "http://127.0.0.1:8000"


def main() -> None:
    with httpx.Client(
        base_url=BASE,
        timeout=180.0,
        headers={"X-API-Key": os.getenv("API_KEY", "dev-key-1")},
    ) as client:
        health = client.get("/health")
        print("health:", health.status_code, health.json())
        assert health.status_code == 200, "服务没起来"

        first = client.post("/chat", json={"message": "A350 商务舱有多少座位？"})
        data = first.json()
        print("\nchat:", first.status_code)
        for key in ("thread_id", "trace_id", "status", "steps", "tokens", "latency_ms"):
            print(f"  {key:11}: {data.get(key)}")
        print("  answer    :", (data.get("answer") or "")[:200])
        print("  citations :", len(data.get("citations") or []))
        assert first.status_code == 200 and data["status"] == "ok", data

        # 第二轮：同一个 thread_id，验证跨请求的会话状态还在
        second = client.post(
            "/chat",
            json={
                "message": "刚才说的座位数，换一种方式再说一遍",
                "thread_id": data["thread_id"],
            },
        )
        data2 = second.json()
        print(
            "\n第二轮:",
            second.status_code,
            "| thread_id 一致:",
            data2.get("thread_id") == data["thread_id"],
        )
        print("  answer:", (data2.get("answer") or "")[:200])


if __name__ == "__main__":
    main()
