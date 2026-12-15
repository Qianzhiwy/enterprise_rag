"""7.2 审批接口验收：重点验幂等——重复批准不能建出两张单。"""

import asyncio
from pathlib import Path

import httpx
import os

BASE = "http://127.0.0.1:8000"
TICKETS = Path(__file__).resolve().parent.parent / "logs" / "tickets.jsonl"
QUESTION = "帮我把这个问题登记成工单：A350 商务舱的座位数在知识库里查不到，需要人工跟进"

import uuid

RUN = uuid.uuid4().hex[:6]


def q(topic: str) -> str:
    return f"帮我把这个问题登记成工单：{topic}，需要人工跟进（批次 {RUN}）"


Q_REJECT = q("员工差旅报销的审批流程在知识库里查不到")
Q_APPROVE = q("公司年假折算规则在知识库里查不到")
Q_RACE = q("供应商付款账期在知识库里查不到")
Q_PENDING = q("客户投诉升级机制在知识库里查不到")


def parse(r: httpx.Response) -> dict:
    """服务端 500 时不要硬解 JSON，否则真正的错误会被 JSONDecodeError 盖住。"""
    if r.status_code >= 500 or "application/json" not in r.headers.get(
        "content-type", ""
    ):
        raise SystemExit(f"服务端异常 HTTP={r.status_code}\n{r.text[:1500]}")
    return r.json()


def ticket_count() -> int:
    if not TICKETS.exists():
        return 0
    with TICKETS.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def trigger(client: httpx.Client, question: str) -> dict:
    r = client.post("/chat", json={"message": question})
    data = parse(r)
    assert r.status_code == 202, (
        f"应该 202 挂起，实际 {r.status_code}；"
        f"answer={data.get('answer','')[:400]!r}"
    )
    assert data["status"] == "pending_approval", data
    return data


async def race_approve(thread_id: str) -> list[int]:
    async with httpx.AsyncClient(
        base_url=BASE,
        timeout=180.0,
        headers={"X-API-Key": os.getenv("API_KEY", "dev-key-1")},
    ) as client:
        results = await asyncio.gather(
            client.post(f"/chat/{thread_id}/approval", json={"approved": True}),
            client.post(f"/chat/{thread_id}/approval", json={"approved": True}),
        )
        return [r.status_code for r in results]


def main() -> None:
    with httpx.Client(
        base_url=BASE,
        timeout=180.0,
        headers={"X-API-Key": os.getenv("API_KEY", "dev-key-1")},
    ) as client:
        before = ticket_count()
        print(f"起始工单数：{before}")

        # ---- 场景 1：拒绝 ----
        data = trigger(client, Q_REJECT)
        print(
            f"\n[1] 挂起 202  thread={data['thread_id']}  requests={[x['tool'] for x in data['approval'].get('requests', [])]}"
        )
        r = client.post(
            f"/chat/{data['thread_id']}/approval",
            json={"approved": False, "reason": "验收拒绝"},
        )
        print(
            f"[1] 拒绝 HTTP={r.status_code}  工单数={ticket_count()}（应仍为 {before}）"
        )
        assert r.status_code == 200, r.text
        assert ticket_count() == before, "拒绝后不该落单"

        # ---- 场景 2：批准 ----
        data = trigger(client, Q_APPROVE)
        thread_b = data["thread_id"]
        r = client.post(
            f"/chat/{thread_b}/approval", json={"approved": True, "reason": "验收批准"}
        )
        print(
            f"\n[2] 批准 HTTP={r.status_code}  工单数={ticket_count()}（应为 {before + 1}）"
        )
        assert r.status_code == 200, r.text
        assert ticket_count() == before + 1, "批准后应 +1"

        # ---- 场景 3：串行重复批准 ----
        r = client.post(
            f"/chat/{thread_b}/approval",
            json={"approved": True, "reason": "手抖又点一次"},
        )
        print(f"[3] 重复批准 HTTP={r.status_code}  工单数={ticket_count()}")
        assert r.status_code == 409, f"重复批准应 409，实际 {r.status_code}"
        assert ticket_count() == before + 1, "重复批准不该再落单"

        # ---- 场景 4：不存在的会话 ----
        r = client.post("/chat/th-not-exist/approval", json={"approved": True})
        print(f"[4] 未知会话 HTTP={r.status_code}")
        assert r.status_code == 404, r.text

        # ---- 场景 5：并发批准 ----
        data = trigger(client, Q_RACE)
        statuses = sorted(asyncio.run(race_approve(data["thread_id"])))
        print(
            f"\n[5] 并发批准 状态={statuses}  工单数={ticket_count()}（应为 {before + 2}）"
        )
        assert statuses == [200, 409], f"并发应一个成功一个被拒，实际 {statuses}"
        assert ticket_count() == before + 2, "并发不该建出两张单"

        # ---- 场景 6：挂起中再发新问题 ----
        data = trigger(client, Q_PENDING)
        r = client.post(
            "/chat", json={"message": "另外再问个别的", "thread_id": data["thread_id"]}
        )
        print(f"[6] 挂起中发新问题 HTTP={r.status_code}")
        assert r.status_code == 409, r.text
        # 收尾：把这个挂起的拒掉，别留垃圾状态
        client.post(f"/chat/{data['thread_id']}/approval", json={"approved": False})

        print(
            "\n全部通过：拒绝不落单、批准只落一单、重复被 409、未知会话 404、并发只落一单"
        )


if __name__ == "__main__":
    main()
