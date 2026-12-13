"""
Token 成本计量。

企业里「这个 Agent 一个月烧多少钱」必须能回答。计费规则放在配置里，
不要硬编码在业务代码里：不同模型、不同供应商、不同采购折扣都不一样。

环境变量（每 1K token 单价，货币单位由 LLM_CURRENCY 决定）：
    LLM_PRICE_INPUT_PER_1K   默认 0（未配置则只统计 token，不计价）
    LLM_PRICE_OUTPUT_PER_1K  默认 0
    LLM_CURRENCY             默认 USD
"""

import os


def _prices() -> tuple[float, float]:
    """每次调用时读环境变量：避免模块导入顺序决定配置是否生效。"""
    return (
        float(os.getenv("LLM_PRICE_INPUT_PER_1K", "0") or 0),
        float(os.getenv("LLM_PRICE_OUTPUT_PER_1K", "0") or 0),
    )


def estimate_cost(tokens_in: int, tokens_out: int) -> float:
    """按 token 数估算本次调用成本。价格未配置时返回 0.0。"""
    input_price, output_price = _prices()
    cost = (tokens_in / 1000) * input_price + (tokens_out / 1000) * output_price
    return round(cost, 6)


def extract_tokens(message: object) -> tuple[int, int]:
    """
    从 LangChain 的 AIMessage 里取出 (输入 token, 输出 token)。

    langchain-core 1.x 把用量放在 usage_metadata；
    部分 provider 还会放在 response_metadata['token_usage']。两个都兜一下。
    """
    usage = getattr(message, "usage_metadata", None) or {}
    if usage:
        return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)

    meta = getattr(message, "response_metadata", None) or {}
    token_usage = meta.get("token_usage") or meta.get("usage") or {}
    return (
        int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0),
        int(
            token_usage.get("completion_tokens")
            or token_usage.get("output_tokens")
            or 0
        ),
    )
