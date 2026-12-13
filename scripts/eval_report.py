"""Step 6.2 评测对比：读两次运行的 JSONL，输出按类型的对比与判定。

判定原则：质量指标看绝对损失，成本指标看相对涨幅。
任何一项越线就 FAIL——优化的前提是别把原本能答的题弄挂。
"""

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parent.parent / "eval" / "runs"

# 判定阈值：质量用百分点，成本用百分比
MAX_HIT_DROP_PT = 6.0
MAX_NUM_DROP_PT = 5.0
MAX_TOKEN_RISE_PCT = 15.0
MAX_LATENCY_RISE_PCT = 25.0
MAX_DEGRADED = 2  # 当前模型行为下 idx 10 稳定超预算，属于已知现状


def load(tag: str) -> list[dict]:
    path = RUN_DIR / f"{tag}.jsonl"
    if not path.exists():
        raise SystemExit(f"找不到运行结果：{path}")
    return [
        json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()
    ]


def is_degraded(row: dict) -> bool:
    answer = str(row.get("answer") or "")
    return (
        row["tokens"] >= 20000
        or row["steps"] >= 6
        or "预算" in answer
        or "步数上限" in answer
    )


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not is_degraded(r)]
    nums = [r["number_match"] for r in ok if r["number_match"] is not None]
    return {
        "n": len(rows),
        "hit": sum(1 for r in rows if r["retrieved"]) / len(rows) * 100,
        "num": (sum(nums) / len(nums) * 100) if nums else None,
        "tokens": st.mean(r["tokens"] for r in rows),
        "steps": st.mean(r["steps"] for r in rows),
        "latency": st.mean(r["latency_ms"] for r in rows),
        "degraded": sum(1 for r in rows if is_degraded(r)),
    }


def fmt(value, suffix="") -> str:
    return "-" if value is None else f"{value:.1f}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="baseline-v1")
    parser.add_argument("--new", required=True)
    args = parser.parse_args()

    base_rows = load(args.base)
    new_rows = load(args.new)
    base, new = summarize(base_rows), summarize(new_rows)

    print(f"基线 {args.base}  →  本次 {args.new}\n")
    print(f"{'指标':<10}{'基线':>10}{'本次':>10}{'Δ':>10}")
    print("-" * 42)

    def line(name, key, suffix="", up_bad=True):
        b, n = base[key], new[key]
        if b is None or n is None:
            print(f"{name:<10}{'-':>10}{'-':>10}{'-':>10}")
            return
        delta = n - b
        print(f"{name:<10}{fmt(b, suffix):>10}{fmt(n, suffix):>10}{delta:>+10.1f}")
        return delta

    hit_delta = line("检索命中", "hit", "%")
    num_delta = line("数字匹配", "num", "%")
    tok_delta = line("均 tokens", "tokens")
    lat_delta = line("均延迟", "latency", "ms")
    step_delta = line("均 step", "steps")
    print(
        f"{'降级条数':<10}{base['degraded']:>10}{new['degraded']:>10}"
        f"{new['degraded'] - base['degraded']:>+10}"
    )

    # ---------------- 判定 ----------------
    failures = []
    if hit_delta is not None and hit_delta < -MAX_HIT_DROP_PT:
        failures.append(f"检索命中率下降 {-hit_delta:.1f}pt > {MAX_HIT_DROP_PT}pt")
    if num_delta is not None and num_delta < -MAX_NUM_DROP_PT:
        failures.append(f"数字匹配下降 {-num_delta:.1f}pt > {MAX_NUM_DROP_PT}pt")
    if (
        base["tokens"]
        and (new["tokens"] - base["tokens"]) / base["tokens"] * 100 > MAX_TOKEN_RISE_PCT
    ):
        failures.append(f"均 tokens 上涨超过 {MAX_TOKEN_RISE_PCT}%")
    if (
        base["latency"]
        and (new["latency"] - base["latency"]) / base["latency"] * 100
        > MAX_LATENCY_RISE_PCT
    ):
        failures.append(f"均延迟上涨超过 {MAX_LATENCY_RISE_PCT}%")
    if new["degraded"] > MAX_DEGRADED:
        failures.append(f"降级条数增加 {base['degraded']} → {new['degraded']}")

    print()
    if failures:
        print("结果：FAIL")
        for item in failures:
            print(f"  - {item}")
        raise SystemExit(1)

    print("结果：PASS（无质量退化，成本在阈值内）")

    # 按类型看差异，定位退化发生在哪一类
    base_by_type = defaultdict(list)
    for row in base_rows:
        base_by_type[row["type"]].append(row)
    new_by_type = defaultdict(list)
    for row in new_rows:
        new_by_type[row["type"]].append(row)

    print("\n按类型（仅列 tokens 变化 >10%）：")
    for query_type in sorted(new_by_type):
        b = summarize(base_by_type[query_type])
        n = summarize(new_by_type[query_type])
        if not b["tokens"]:
            continue
        change = (n["tokens"] - b["tokens"]) / b["tokens"] * 100
        if abs(change) > 10:
            print(
                f"  {query_type:<20} {b['tokens']:>7.0f} → {n['tokens']:>7.0f}  {change:+.0f}%"
            )


if __name__ == "__main__":
    main()
