"""
P0 观测报表：读 logs/audit.jsonl，产出「按 profile 汇总」和「按 trace 回放」。

三条设计原则（面试可以直接讲）：
  1. 零依赖：不 import 项目内任何模块。数据库挂了、config 缺 key 的时候，
     这个脚本仍然要能跑，否则你没工具在事故现场取证。
  2. 只读：不写库、不落盘、不触发任何模型调用。
  3. 口径显式：events 按行计数，requests 按 trace_id 去重。一次"主挂兜底接管"
     的请求会产生两条 llm_call（一条 error + 一条 degraded），所以 events > requests
     是正常现象，不是脏数据。

用法：
    python scripts/p0_report.py
    python scripts/p0_report.py --since 2026-12-03
    python scripts/p0_report.py --trace smoke-fallback
"""

import argparse
from collections import defaultdict
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import profile
import sys

# Windows 控制台默认 GBK，直接 print 中文会抛 UnicodeEncodeError
_reconfigure = getattr(sys.stdout, "reconfigure", None)
if callable(_reconfigure):
    _reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = PROJECT_ROOT / "logs/audit.jsonl"

# 同一条 trace_id 被复用（重跑测试）时，用时间间隔切分「执行批次」
RUN_GAP_SECONDS = 120


# ----------------------------------------------------------------------
# 统计工具
# ----------------------------------------------------------------------


def percentile(values: list[int], p: int) -> int:
    """最近秩法，和 observability/metrics.py 保持同一口径。

    rank = ceil(p/100 * n)，取第 rank 个（1-based）。
    整数写法 (p*n + 99)//100 就是为了不引入浮点误差。
    """
    if not values:
        return 0
    data = sorted(values)
    rank = (p * len(data) + 99) // 100
    rank = min(max(rank, 1), len(data))
    return data[rank - 1]


def parse_ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def preview(event: dict, limit: int = 62) -> str:
    """从 payload 里抽一段最有用的人类可读文本。"""
    payload = event.get("payload") or {}
    prompt = str(payload.get("prompt") or payload.get("input") or "")
    response = str(payload.get("response") or "")
    text = f"{prompt} -> {response}" if response else (prompt or "-")
    return text.replace("\n", " ")[:limit]


def split_runs(
    rows: list[dict], gap_seconds: int = RUN_GAP_SECONDS
) -> list[list[dict]]:
    """按时间间隔把同 trace_id 的记录切成多次独立执行。"""
    runs: list[list[dict]] = []
    current: list[dict] = []
    prev: datetime | None = None
    for ev in rows:
        ts = parse_ts(ev.get("ts") or "")

        if (
            prev is not None
            and ts is not None
            and (ts - prev).total_seconds() > gap_seconds
        ):
            runs.append(current)
            current = []
        current.append(ev)
        if ts is not None:
            prev = ts
    if current:
        runs.append(current)
    return runs


# ----------------------------------------------------------------------
# 读取
# ----------------------------------------------------------------------
def load_events(path: Path, since: str = "") -> tuple[list[dict], int]:
    if not path.exists():
        print(f"[错误] 找不到审计文件：{path}")
        print("       先跑一次 scripts/p0_smoke_test.py 生成数据。")
        sys.exit(1)

    events: list[dict] = []
    broken = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                broken += 1  # 进程被 kill 时最后一行可能只写了半截
                continue
            if since and str(ev.get("ts", "")) < since:
                continue
            events.append(ev)
    return events, broken


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def summarize(event: list[dict]):

    kinds: Counter = Counter()
    kind_errors: Counter = Counter()
    errors: Counter = Counter()
    traces: dict[str, dict] = defaultdict(lambda: {"rows": [], "ts": []})

    profiles: dict[str, dict] = defaultdict(
        lambda: {
            "events": 0,
            "ok": 0,
            "degraded": 0,
            "errors": 0,
            "latencies": [],
            "tokens_in": 0,
            "tokens_out": 0,
            "cost": 0.0,
            "traces": set(),
            "models": Counter(),
        }
    )

    for ev in event:
        kind = str(ev.get("kind") or "?")
        status = str(ev.get("status") or "?")
        name = str(ev.get("name") or "?")
        latency = int(ev.get("latency") or 0)
        trace_id = str(ev.get("trace_id") or "-")

        kinds[kind] += 1

        if kind == "llm_call":
            p = profiles[name]
            p["events"] += 1
            p["traces"].add(ev.get("trace_id") or "-")
            p["tokens_in"] += int(ev.get("tokens_in") or 0)
            p["tokens_out"] += int(ev.get("tokens_out") or 0)
            p["cost"] += float(ev.get("cost") or 0.0)
            if ev.get("model"):
                p["models"][ev.get("model")] += 1

            if status == "ok":
                p["ok"] += 1
                p["latencies"].append(latency)
            elif status == "degraded":
                p["degraded"] += 1
                p["latencies"].append(latency)
            elif status == "error":
                p["errors"] += 1  # 失败耗时不计入分位

        if status == "error":
            kind_errors[kind] += 1
            errors[(str(ev.get("error_code") or "unknown"), name)] += 1

        t = traces[trace_id]
        t["rows"].append(ev)
        if ev.get("ts"):
            t["ts"].append(ev["ts"])
    return profiles, kinds, kind_errors, errors, traces


# ----------------------------------------------------------------------
# 打印：总览
# ----------------------------------------------------------------------
def print_overview(path: Path, events: list[dict], broken: int) -> None:
    trace_ids = {e.get("trace_id") or "-" for e in events}
    stamps = sorted(str(e["ts"]) for e in events if e.get("ts"))
    print("=" * 108)
    print(f"审计文件：{path}")
    print(
        f"事件 {len(events)}行    请求(trace) {len(trace_ids)}条    损坏行 {broken}条"
    )
    if stamps:
        print(f"时间范围：{stamps[0]} ~ {stamps[-1]}")
    print("=" * 108)


def print_profiles(profiles: dict[str, dict]) -> None:
    if not profiles:
        print("\n[空] 没有 llm_call 事件")
        return
    print(
        "\n【按 profile 汇总】  err_rate = errors / (ok + degraded + errors)，降级算成功"
    )
    print(
        f"{'profile':<10}{'events':>7}{'traces':>7}{'ok':>5}{'degr':>6}{'err':>5}"
        f"{'err_rate':>9}{'p50':>7}{'p95':>7}{'tok_in':>8}{'tok_out':>9}{'cost$':>9}  model"
    )
    print("-" * 98)
    for name in sorted(profiles, key=lambda n: -profiles[n]["events"]):
        p = profiles[name]
        settled = p["ok"] + p["degraded"] + p["errors"]
        err_rate = p["errors"] / settled if settled else 0.0
        model = p["models"].most_common(1)[0][0] if p["models"] else "-"
        print(
            f"{name:<10}{p['events']:>7}{len(p['traces']):>7}{p['ok']:>5}{p['degraded']:>6}"
            f"{p['errors']:>5}{err_rate:>9.2f}{percentile(p['latencies'], 50):>7}"
            f"{percentile(p['latencies'], 95):>7}{p['tokens_in']:>8}{p['tokens_out']:>9}"
            f"{p['cost']:>9.4f}  {model}"
        )
    print(
        "  说明：p50/p95 只统计 ok + degraded 的延迟；error 的 2s 超时混进去会把分位拉低。"
    )


def print_kinds(kinds, kind_errors) -> None:
    print("\n【按事件类型】")
    for kind, count in kinds.most_common():
        print(f"  {kind:<14}{count:>5} 条   其中失败 {kind_errors.get(kind, 0)} 条")


def print_errors(errors, top: int) -> None:
    if not errors:
        print("\n【错误码】无")
        return
    print("\n【错误码 Top】")
    for (code, name), count in errors.most_common(top):
        print(f"  {code:<16}{count:>4}次         出现在profile/tool = {name}")


def print_traces(traces: dict[str, dict], top: int, gap: int) -> None:
    print(f"\n【最近 {top} 条请求】（按 trace_id 聚合）")
    rows = sorted(
        traces.items(),
        key=lambda kv: (kv[1]["ts"][-1] if kv[1]["ts"] else ""),
        reverse=True,
    )[:top]
    print(
        f"  {'trace_id':<24}{'runs':>6}{'steps':>7}{'err':>5}{'degr':>6}{'sum_ms':>9}  链路（最近一次）"
    )
    for trace_id, t in rows:
        runs = split_runs(sorted(t["rows"], key=lambda e: str(e.get("ts", ""))), gap)
        last = runs[-1]  # 只展示最近一次执行，避免多次重跑串联成假链路
        steps = len(last)
        errs = sum(1 for e in last if e.get("status") == "error")
        degr = sum(1 for e in last if e.get("status") == "degraded")
        sum_ms = sum(int(e.get("latency_ms") or 0) for e in last)
        chain = " -> ".join(f"{e.get('kind')}:{e.get('name')}" for e in last[:5])
        if steps > 5:
            chain += " -> ..."
        print(
            f"  {trace_id:<24}{len(runs):>6}{steps:>7}{errs:>5}{degr:>6}"
            f"{sum_ms:>9}  {chain}"
        )
    print("  runs：该 trace_id 被执行过几次；steps/err/degr/sum_ms 只算最近一次。")


def print_hints(events: list[dict]) -> None:
    hints = []
    if events and all(float(e.get("cost_usd") or 0) == 0 for e in events):
        hints.append("全部 cost_usd 为 0：LLM_PRICE_* 未配置，成本列不能用于成本分析。")
    trace_ids = [str(e.get("trace_id") or "-") for e in events]
    if len(trace_ids) != len(set(trace_ids)):
        hints.append(
            "存在重复 trace_id：审计是追加写的，重跑测试会复用；用 --since 或 --trace 定位单次。"
        )
    if hints:
        print("\n【提示】")
        for h in hints:
            print(f"  - {h}")


# ----------------------------------------------------------------------
# 打印：单条链路回放
# ----------------------------------------------------------------------
def _print_run(rows: list[dict], index: int = 0, total: int = 1) -> None:
    first, last = rows[0], rows[-1]
    t0 = parse_ts(str(first.get("ts", "")))
    t1 = parse_ts(str(last.get("ts", "")))
    wall = ""
    if t0 and t1:
        wall_ms = int((t1 - t0).total_seconds() * 1000) + int(last.get("latency", 0))
        wall = f"   墙钟约 {wall_ms} ms"

    title = f"执行 {index}/{total}" if total > 1 else "链路"
    stamp = str(first.get("ts", ""))
    print(f"\n--- {title}   开始于 {stamp}{wall}   共 {len(rows)} 步 ---")
    print(
        f"{'#':<3}{'时刻UTC':<14}{'kind':<12}{'name':<20}{'flag':<5}{'status':<10}"
        f"{'ms':>7}{'try':>5}  {'error':<10}preview"
    )
    print("-" * 118)

    for i, ev in enumerate(rows, 1):
        ts = str(ev.get("ts", ""))
        clock = ts[11:23] if len(ts) >= 23 else ts
        status = str(ev.get("status", "?"))
        flag = {"error": "!!", "degraded": "~~", "forbidden": "##"}.get(status, "")
        print(
            f"{i:<3}{clock:<14}{str(ev.get('kind') or '-'):<12}{str(ev.get('name') or '-'):<20}"
            f"{flag:<5}{status:<10}{int(ev.get('latency_ms') or 0):>7}"
            f"{int(ev.get('attempts') or 1):>5}  {str(ev.get('error_code') or '-'):<10}{preview(ev)}"
        )

    errs = [e for e in rows if e.get("status") == "error"]
    degraded = [e for e in rows if e.get("status") == "degraded"]

    if errs:
        print("  失败：")
        for ev in errs:
            print(
                f"    - {ev.get('name')}: code={ev.get('error_code') or '?'} "
                f"attempts={ev.get('attempts')} model={ev.get('model') or '-'}"
            )
    if degraded:
        print(
            "  降级：主路径失败，最终由兜底模型完成（这部分请求在指标里体现为 degraded）"
        )
        for ev in degraded:
            print(
                f"    - {ev.get('name')}: model={ev.get('model') or '-'} "
                f"latency={ev.get('latency_ms')}ms"
            )


def print_trace(events: list[dict], trace_id: str, gap: int = RUN_GAP_SECONDS) -> None:
    rows = [e for e in events if str(e.get("trace_id") or "-") == trace_id]
    if not rows:
        print(f"[空] 没有 trace_id = {trace_id} 的记录")
        print("     先不带参数跑一次，从【最近 N 条请求】里挑一个 trace_id。")
        return
    rows.sort(key=lambda e: str(e.get("ts", "")))
    runs = split_runs(rows, gap)

    first = rows[0]
    print("=" * 118)
    print(
        f"Trace {trace_id}    tenant={first.get('tenant_id') or '-'}   "
        f"user={first.get('user_id') or '-'}   总记录 {len(rows)} 条"
    )
    print("=" * 118)
    if len(runs) > 1:
        print(
            f"[注意] 该 trace_id 有 {len(runs)} 次独立执行（相邻事件间隔 > {gap}s）。"
        )
        print("       这是重跑测试复用 trace_id 的结果，下面按批次分开看。")
        print("       若某次执行被误切，用 --gap 调大间隔阈值。")

    for i, run in enumerate(runs, 1):
        _print_run(run, i, len(runs))


def main():
    parser = argparse.ArgumentParser(description="P0 观测报表（只读审计 JSONL）")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="审计文件路径")
    parser.add_argument("--trace", default="", help="只回放指定 trace_id")
    parser.add_argument(
        "--since", default="", help="只统计 ts >= 该时间，如 2026-12-03"
    )
    parser.add_argument("--top", type=int, default=10, help="展示多少条请求/错误码")
    parser.add_argument(
        "--gap",
        type=int,
        default=RUN_GAP_SECONDS,
        help="同一 trace_id 相邻事件超过多少秒视为另一次执行",
    )
    args = parser.parse_args()

    events, broken = load_events(args.log, args.since)

    if args.trace:
        print_trace(events, args.trace, args.gap)
        return

    print_overview(args.log, events, broken)
    profiles, kinds, kind_errors, errors, traces = summarize(events)
    print_profiles(profiles)
    print_kinds(kinds, kind_errors)
    print_errors(errors, args.top)
    print_traces(traces, args.top, args.gap)
    print_hints(events)

    print("\n查看单条链路明细：python scripts/p0_report.py --trace <trace_id>")


if __name__ == "__main__":
    main()
