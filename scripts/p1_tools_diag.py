"""诊断：确认网关真的把工具绑给了模型。"""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from llm.gateway import get_gateway
from tools import get_registry

gw = get_gateway()
tools = [spec.tool for spec in get_registry().specs()]

print("1) 当前已缓存的模型 key：")
for key in gw._models:
    print("   ", key)

print("\n2) 带工具构建的模型对象：")
for name in ("main", "fast"):
    built = gw._build_model(gw.registry.get(name), None, tools)
    bound = getattr(built, "kwargs", {}) or {}
    print(
        f"   {name:<5} type={type(built).__name__:<16} tools={len(bound.get('tools') or [])}"
    )

print("\n3) 真实调用（每个 profile 一次）：")
for name in ("main", "fast"):
    try:
        res = gw.chat(
            [
                SystemMessage(content="你是知识库助手，涉及企业事实必须调用工具。"),
                HumanMessage(content="CloudWay 的空客A350商务舱有多少个座位？"),
            ],
            profile=name,
            tools=tools,
        )
    except Exception as exc:
        print(f"   {name:<5} 异常：{type(exc).__name__}: {exc}"[:200])
        continue

    message = res.message
    print(f"   {name:<5} model={res.model} tool_calls={message.tool_calls}")
    print(f"        content[:80]={str(message.content)[:80]!r}")
    print(
        f"        additional_kwargs={json.dumps(message.additional_kwargs, ensure_ascii=False, default=str)[:200]}"
    )
