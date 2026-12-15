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
MAX_DEGRADED = 2  # 质量降级上限：只统计"模型没给出答案、只剩兜底话术"的题


def load(tag: str) -> list[dict]:
    path = RUN_DIR / f"{tag}.jsonl"
    if not path.exists():
        raise SystemExit(f"找不到运行结果：{path}")
    return [
        json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()
    ]


# 质量降级 = 模型没给出答案，只剩兜底话术。
# 不要把 tokens/steps 超线算进来——那是成本，成本由 MAX_TOKEN_RISE_PCT 管。
# 混在一起会让单次抽样抖动直接变成"质量退化"：32 题样本下同一份代码
# 实测 degraded 会在 1 / 2 / 3 之间跳变，硬门禁必然误报。
_DEGRADED_MARKERS = (
    "已达到单轮查询步数上限",
    "继续查询会超出单轮预算",
    "本轮处理时间超过上限",
    "抱歉，这次没能生成回答",
)


def is_degraded(row: dict) -> bool:
    answer = str(row.get("answer") or "").strip()
    if not answer:
        return True
    return any(marker in answer for marker in _DEGRADED_MARKERS)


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
    parser.add_argument(
        "--prev",
        default=None,
        help="上一次运行 tag；提供时降级需连续两次超线才判定 FAIL",
    )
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
        prev_degraded = summarize(load(args.prev))["degraded"] if args.prev else None

        if prev_degraded is None:
            failures.append(
                f"降级条数增加 {base['degraded']} → {new['degraded']}"
                "（未提供 --prev，按单次判定；建议复跑后用 --prev 复核）"
            )
        elif prev_degraded > MAX_DEGRADED:
            failures.append(
                f"降级条数连续两次超线：{args.prev}={prev_degraded} → {new['degraded']}"
            )
        else:
            print(
                f"[提示] 本次降级 {new['degraded']} 条，上一次（{args.prev}）为 "
                f"{prev_degraded} 条，判定为单次抽样抖动，不阻断。"
            )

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
