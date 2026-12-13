"""8.2 多租户隔离验收：同一个问题，两个租户，一个能答一个答不出。

选 Mumbai -> Sydney 这条，是因为它已经验证过答案在库里（11h 00m），
能排除"acme 答不出是因为问题本身没答案"这种假阳性。
"""

import os

import httpx

BASE = "http://127.0.0.1:8000"
QUESTION = "What is the travel time from Mumbai to Sydney?"

KEYS = {
    "demo": os.getenv("KEY_DEMO", "dev-key-1"),
    "acme": os.getenv("KEY_ACME", "dev-key-2"),
}


def ask(client: httpx.Client, key: str) -> dict:
    headers = {"X-API-Key": key}
    r = client.post("/chat", json={"message": QUESTION}, headers=headers)
    data = r.json()

    if r.status_code == 202:
        # 检索不到时模型可能想建单，评测里一律拒绝，保证零副作用
        tid = data["thread_id"]
        r = client.post(
            f"/chat/{tid}/approval",
            json={"approved": False},
            headers=headers,
        )
        data = r.json()

    r.raise_for_status()
    return data


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=240.0) as c:
        demo = ask(c, KEYS["demo"])
        acme = ask(c, KEYS["acme"])

    for name, d in (("demo", demo), ("acme", acme)):
        print(
            f"{name:5} status={d['status']:<4} "
            f"citations={len(d['citations'])}  "
            f"answer={(d.get('answer') or '')[:90]!r}"
        )

    ok = len(demo["citations"]) > 0 and len(acme["citations"]) == 0
    print(("PASS" if ok else "FAIL") + "  demo 有证据 / acme 无证据")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
