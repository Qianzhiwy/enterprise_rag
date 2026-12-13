"""graph/policy.py 的判定单测：这是"必须"类的规则，不能靠模型自觉。"""

from graph.policy import wants_ticket

CASES = [
    ("帮我把这个问题登记成工单：A350 座位数查不到", True),
    ("请提交一条投诉单", True),
    ("给我开个工单", True),
    ("我想报个问题单", True),
    ("这个工单进度怎么样了", False),  # 没有动词，是查询不是登记
    ("工单系统怎么用", False),  # 没有动词
    ("A350 商务舱有多少座位", False),
    ("帮我建个知识库", False),  # 有动词没有名词
]

for text, expected in CASES:
    got = wants_ticket(text)
    print(f"  {got!s:<5} {text}")
    assert got == expected, f"期望 {expected}，实际 {got}：{text}"

print("\nStep policy 通过：显式建单识别 8/8")
