"""MCP 端到端验收：起 stdio server → 列工具 → 调一次检索 → 校验结构。"""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp_types import TextContent

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = ["calculator", "get_current_time", "get_document", "knowledge_search"]


async def main() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env={
            **os.environ,
            "MCP_TENANT_ID": "demo",
            "MCP_USER_ID": "mcp-check",
            "PYTHONPATH": str(ROOT),
        },
        cwd=str(ROOT),
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            names = sorted(t.name for t in tools.tools)
            ok = names == EXPECTED
            print(
                f"[{'PASS' if ok else 'FAIL'}] 工具列表 expect={EXPECTED} got={names}"
            )

            result = await session.call_tool(
                "knowledge_search",
                {"query": "A350 商务舱有多少个座位"},
            )
            block = result.content[0]
            if not isinstance(block, TextContent):
                raise RuntimeError(f"预期文本返回，实际得到 {type(block).__name__}")

            text = block.text
            print(f"返回长度 {len(text)} 字，前 260 字：\n{text[:260]}\n")
            print(f"\n返回长度 {len(text)} 字，前 260 字：\n{text[:260]}\n")

            payload = json.loads(text)
            hit = payload.get("status") == "success" and bool(payload.get("citations"))
            print(
                f"[{'PASS' if hit else 'FAIL'}] 检索返回 citations={len(payload.get('citations') or [])}"
            )

    if not (ok and hit):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
