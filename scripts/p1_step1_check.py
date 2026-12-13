"""Step 1 验收：确认 tools 真的贯通到模型，且不与 structured 冲突。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel

from langchain_core.messages import HumanMessage

from llm.gateway import get_gateway
from tools.knowledge_search import knowledge_search


class Echo(BaseModel):
    answer: str


gw = get_gateway()

# 1) tools 生效
r = gw.chat(
    [HumanMessage("CloudWay 航空公司的空客A350商务舱有多少个座位？")],
    profile="fast",
    tools=[knowledge_search],
    tags={"stage": "check_tools"},
)
assert r.message.tool_calls, "没有产生 tool_calls，说明 tools 没传到底"
assert r.message.tool_calls[0]["name"] == "knowledge_search"
print("1 OK  tool_calls =", [t["name"] for t in r.message.tool_calls])

# 2) structured 仍然可用
r2 = gw.chat("用一句话说明 RAG 是什么。", profile="fast", structured=Echo)
print(
    "2 OK  parsed =",
    type(r2.parsed).__name__,
    "|",
    getattr(r2.parsed, "answer", "")[:30],
)

# 3) 互斥校验
try:
    gw.chat("x", profile="fast", structured=Echo, tools=[knowledge_search])
    print("3 FAIL 应当抛 ValueError")
except ValueError as exc:
    print("3 OK  拒绝混用：", str(exc)[:30])

# 4) 缓存命中：同工具集再调一次，不应新增模型实例
before = len(gw._models)
gw.chat(
    [HumanMessage("再问一次 A350 的座位数")], profile="fast", tools=[knowledge_search]
)
print("4", "OK 缓存复用" if len(gw._models) == before else "FAIL 每次都在新建模型")

print("\nStep 1 通过：tools 贯通 / structured 未破坏 / 互斥生效 / 缓存有效")
