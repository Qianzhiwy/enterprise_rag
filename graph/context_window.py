"""历史压缩：保留工具返回的原始结构，只截断超长的正文字段。

设计约束：
1. 不替换 payload 结构，只压缩字符串字段 → 模型的工具认知保持一致
2. citations / document_id 这类"指针"字段永远完整 → 后续工具调用不依赖被截内容
3. 压缩是幂等的（看到 folded 就跳过）→ 不会一层层叠加丢失
"""

import json
from langchain_core.messages import ToolMessage

DIGEST_CHARS = 300


def _compress(text: str, limit: int) -> str:
    """把 payload 里的超长字符串截短，其余字段原样保留。"""
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        payload = None

    # 非 JSON 的工具输出：直接截断，保持它本来就不是 JSON 这个事实
    if not isinstance(payload, dict):
        return text if len(text) <= limit else text[:limit] + "…"

    if payload.get("folded"):
        return text

    compressed = {}
    for key, value in payload.items():
        if isinstance(value, str) and len(value) > limit:
            compressed[key] = (
                value[:limit]
                + f"…（原文 {len(value)} 字已截断，需要全文请重新调用该工具）"
            )
        else:
            compressed[key] = value

    compressed["folded"] = True
    return json.dumps(compressed, ensure_ascii=False, default=str)


def fold_old_tool_results(messages: list, keep_recent: int = 2) -> list:
    """最近 keep_recent 条工具结果保留原文，更早的压缩长字段。"""
    tool_indices = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, ToolMessage)
    ]

    if len(tool_indices) <= keep_recent:
        return messages

    to_fold = set(tool_indices[:-keep_recent])

    result: list = []
    for index, message in enumerate(messages):
        if index not in to_fold:
            result.append(message)
            continue

        original = str(message.content or "")
        compressed = _compress(original, DIGEST_CHARS)

        if compressed == original:  # 没有可压的，别重建对象
            result.append(message)
            continue

        result.append(
            ToolMessage(
                content=compressed,
                tool_call_id=message.tool_call_id,
                name=message.name,
            )
        )

    return result
