"""Step 9.1 验收：分解器要"该拆的拆、不该拆的不拆"。

这一步只看分解结果的语义质量，不接检索、不改主链路。
"""

from retrieval.multi_query import decompose, should_decompose

CASES = [
    (
        "英文对比",
        "How do visa requirements for the Schengen Zone compare to those for the UK?",
    ),
    ("中文对比", "A380 和 Boeing 787 的经济舱座位有什么区别？"),
    ("否定样本", "What is the baggage allowance for economy class?"),
]


def main() -> None:
    for name, query in CASES:
        flag = should_decompose(query)
        print(f"\n[{name}] should_decompose={flag}")
        print(f"  query: {query}")
        if flag:
            for i, sub in enumerate(decompose(query), start=1):
                print(f"  sub{i}: {sub}")
        else:
            print("  （不分解，走单路）")


if __name__ == "__main__":
    main()
