"""
工具包入口。

这个文件的作用有三个：
1. 让 tools 变成真正的包（有 __init__.py），彻底消除
   "from tools import knowledge_search" 到底是模块还是函数 的歧义；
2. 统一注册所有工具，别处只调 get_registry()；
3. 延迟构建：导入 tools 时不加载 RAG 索引，等第一次用注册表才加载。
"""

import threading

from tools.registry import ToolRegistry, ToolRisk, ToolSpec

_REGISTRY: ToolRegistry | None = None
_LOCK = threading.Lock()


def build_registry() -> ToolRegistry:
    # 放在函数内 import：避免 import tools 时就把 RAG / BM25 / 向量库全拉起来
    from tools.calculator import calculator
    from tools.create_ticket import create_ticket
    from tools.get_current_time import get_current_time
    from tools.get_document import get_document
    from tools.knowledge_search import knowledge_search

    registry = ToolRegistry()

    # 知识库检索是最慢的（混合检索 + rerank），给足超时
    registry.register(
        knowledge_search,
        risk=ToolRisk.READ,
        timeout_s=60.0,
        max_output_chars=14000,
    )
    registry.register(
        get_document,
        risk=ToolRisk.READ,
        timeout_s=10.0,
        max_output_chars=14000,
    )
    registry.register(get_current_time, risk=ToolRisk.READ, timeout_s=3.0)
    registry.register(calculator, risk=ToolRisk.READ, timeout_s=3.0)
    # 唯一写操作：有副作用、可重试会重复建单 → 风险 WRITE、必须人工确认
    registry.register(
        create_ticket,
        risk=ToolRisk.WRITE,
        requires_approval=True,
        timeout_s=10.0,
    )

    return registry


def get_registry() -> ToolRegistry:
    """进程内单例。写法与你 P0 的 get_gateway() 保持一致。"""
    global _REGISTRY
    if _REGISTRY is None:
        with _LOCK:
            if _REGISTRY is None:
                _REGISTRY = build_registry()
    return _REGISTRY


__all__ = ["ToolRegistry", "ToolRisk", "ToolSpec", "build_registry", "get_registry"]
