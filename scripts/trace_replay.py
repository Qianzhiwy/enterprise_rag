"""按 trace_id 回放一条完整链路：agent → approval → tools → ... → finalize。"""

import json
import sys
from collections import defaultdict
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "audit.jsonl"


def load_events() -> list[dict]:
    if not LOG_PATH.exists():
        print(f"审计文件不存在：{LOG_PATH}")
        sys.exit(1)

    events = []
    with LOG_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def group_by_trace(events: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for event in events:
        grouped[event.get("trace_id") or "-"].append(event)
    return grouped


def sort_key(event: dict) -> tuple:
    seq = (event.get("payload") or {}).get("node_seq")
    return (seq if isinstance(seq, int) else 10**6, event.get("ts") or "")


def detail(event: dict) -> str:
    payload = event.get("payload") or {}
    kind = event.get("kind")

    if kind == "tool_call":
        args = json.dumps(payload.get("input", ""), ensure_ascii=False)
        return args[:50]
    if kind == "llm_call":
        return (
            f"model={event.get('model')} attempts={event.get('attempts')} "
            f"in={event.get('tokens_in')} out={event.get('tokens_out')}"
        )
    if kind == "graph_step":
        keys = (
            "budget_reason",
            "steps",
            "tokens_used",
            "elapsed_ms",
            "approved",
            "tool_status",
            "step",
        )
        return " ".join(f"{k}={payload[k]}" for k in keys if k in payload)
    return ""


def replay(trace_id: str, events: list[dict]) -> None:
    rows = sorted(events, key=sort_key)
    if not rows:
        print(f"没有 trace_id={trace_id} 的记录")
        return

    print(f"\n=== trace {trace_id}（{len(rows)} 条）===")
    print(
        f"{'seq':>3}  {'time':<13} {'kind':<11} {'name':<20} {'status':<9} {'lat':>7}  detail"
    )
    print("-" * 118)

    for event in rows:
        seq = (event.get("payload") or {}).get("node_seq")
        seq_text = f"{seq:>3}" if isinstance(seq, int) else "  -"
        ts = (event.get("ts") or "")[11:23]
        print(
            f"{seq_text}  {ts:<13} {event.get('kind',''):<11} "
            f"{str(event.get('name',''))[:20]:<20} {event.get('status',''):<9} "
            f"{int(event.get('latency_ms') or 0):>6}ms  {detail(event)}"
        )

    # 相邻记录间隔超过 1 秒，标出来：往往就是审批等待或外部系统响应慢
    print("\n大间隔（>1s）：")
    from datetime import datetime

    def parse(ts: str) -> datetime:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))

    gaps = 0
    for prev, cur in zip(rows, rows[1:]):
        try:
            delta = (parse(cur["ts"]) - parse(prev["ts"])).total_seconds()
        except Exception:
            continue
        if delta > 1.0:
            gaps += 1
            print(f"  {delta:6.1f}s  {prev.get('name')} → {cur.get('name')}")
    if not gaps:
        print("  无")

    tokens = sum(
        int(e.get("tokens_in") or 0) + int(e.get("tokens_out") or 0) for e in rows
    )
    cost = sum(float(e.get("cost_usd") or 0) for e in rows)
    tools = [e for e in rows if e.get("kind") == "tool_call"]
    degraded = [e for e in rows if e.get("status") in ("degraded", "forbidden")]

    print("\n汇总：")
    print(f"  工具调用 : {[e.get('name') for e in tools] or '（无）'}")
    print(f"  tokens   : {tokens}")
    print(f"  成本     : {cost:.6f}")
    print(f"  异常状态 : {[e.get('status') for e in degraded] or '（无）'}")


def main() -> None:
    events = load_events()
    grouped = {tid: rows for tid, rows in group_by_trace(events).items() if tid != "-"}

    if len(sys.argv) > 1:
        for trace_id in sys.argv[1:]:
            replay(trace_id, grouped.get(trace_id, []))
        return

    recent = sorted(grouped, key=lambda t: max(e.get("ts") or "" for e in grouped[t]))[
        -3:
    ]
    for trace_id in recent:
        replay(trace_id, grouped[trace_id])


if __name__ == "__main__":
    main()
