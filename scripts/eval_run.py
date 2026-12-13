"""Step 6.1 评测执行：分层抽样跑固定题集，落原始结果（不做判定）。

为什么先落原始数据再出报告：一次跑 8 分钟，报告改了要重跑就太贵。
原始结果落盘后，判定逻辑可以反复改、反复对比。
"""

import argparse
import csv
import json
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import HumanMessage
from langgraph.types import Command


from graph.state import GraphState
from graph.workflow import create_workflow

DATASET = Path(
    r"D:\vscodeProgram\AgentProgram\RAG-Multi-Corpus\datasets"
    r"\Dataset categories - queries_01122025.csv"
)
OUT_DIR = Path(__file__).resolve().parent.parent / "eval" / "runs"
SEED = 42

NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def numbers(text: str) -> set[str]:
    return set(NUM_RE.findall((text or "").replace(",", "")))


def stem(name: str) -> str:
    return Path(str(name or "")).stem.strip().lower()


def load_cases(per_type: int) -> list[dict]:
    with DATASET.open("r", encoding="utf-8") as fh:
        rows = [
            row
            for row in csv.DictReader(fh)
            if (row.get("Enterprise Name") or "").strip().lower().startswith("cloudway")
        ]

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        facts = json.loads(row["Supporting Facts"])
        case = {
            "type": row["Query Type"],
            "query": row["Query"],
            "files": [stem(f.get("filename", "")) for f in facts],
            "facts": " ".join(str(f.get("text", "")) for f in facts),
        }
        grouped.setdefault(case["type"], []).append(case)

    rng = random.Random(SEED)
    picked: list[dict] = []
    for query_type, cases in sorted(grouped.items()):
        k = min(per_type, len(cases))
        picked.extend(rng.sample(cases, k))
    return picked


def ask(flow, case: dict, index: int) -> dict:
    thread_id = f"eval-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    payload = cast(
        GraphState,
        {
            "messages": [HumanMessage(content=case["query"])],
            "user_id": "u-eval",
            "tenant_id": "eval",
            "trace_id": f"eval-{index:03d}-{uuid.uuid4().hex[:6]}",
            "node_seq": 0,
        },
    )

    began = time.perf_counter()
    out: dict[str, Any] = flow.invoke(payload, config=config)
    latency_ms = int((time.perf_counter() - began) * 1000)

    interrupted = "__interrupt__" in out
    if interrupted:
        # 评测里不做人工审批：一律拒绝，保证零副作用
        out = flow.invoke(
            Command(resume={"approved": False, "reason": "评测自动拒绝"}),
            config=config,
        )

    citations = out.get("citations") or []
    got_files = {
        stem(c.get("file_name") or "") for c in citations if isinstance(c, dict)
    }

    answer = str(out.get("answer") or "")
    fact_numbers = numbers(case["facts"])
    answer_numbers = numbers(answer)
    number_match = (
        len(fact_numbers & answer_numbers) / len(fact_numbers) if fact_numbers else None
    )

    return {
        "index": index,
        "type": case["type"],
        "query": case["query"],
        "expected_files": case["files"],
        "got_files": sorted(got_files),
        "retrieved": bool(got_files & set(case["files"])),
        "number_match": number_match,
        "answer": answer,
        "steps": int(out.get("step_count") or 0),
        "tokens": int(out.get("tokens_used") or 0),
        "latency_ms": latency_ms,
        "interrupted": interrupted,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-type", type=int, default=4)
    parser.add_argument("--tag", default="run")
    args = parser.parse_args()

    cases = load_cases(args.per_type)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.tag}.jsonl"

    flow = create_workflow()
    print(f"题数 {len(cases)}，结果写入 {out_path.name}\n")

    records = []
    with out_path.open("w", encoding="utf-8") as fh:
        for index, case in enumerate(cases, start=1):
            record = ask(flow, case, index)
            records.append(record)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

            hit = "✓" if record["retrieved"] else "✗"
            num = (
                f"{record['number_match']:.0%}"
                if record["number_match"] is not None
                else "  -"
            )
            print(
                f"{index:>2} [{case['type'][:12]:<12}] {hit} 数字{num:>4} "
                f"tok={record['tokens']:>5} step={record['steps']} "
                f"{record['latency_ms']:>6}ms  {case['query'][:44]}"
            )

    print(f"\n完成 {len(records)} 条 → {out_path}")


if __name__ == "__main__":
    main()
