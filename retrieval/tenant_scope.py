"""租户 → 可检索文档范围。

为什么需要这一层：
    BM25 和向量检索都是全库召回，没有天然租户边界。
    身份穿到 state 不等于数据隔离 -- 检索不过滤，A 租户照样召回 B 的文档。

为什么用 document_id 白名单而不是重跑索引：
    现有 1633 个 chunk 没有 tenant_id 字段，重灌索引要重新 embedding，
    并会让 baseline-v1 / window-v1 失去可比性。
    先做应用层过滤，索引级分区记为已知债务。

安全默认：
    未配置的租户 -> 空集合（什么都看不到），不是全开。
"""

import json
from functools import lru_cache
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "tenants.json"


@lru_cache(maxsize=1)
def _rules() -> dict[str, list[str]]:
    if not CONFIG_PATH.exists():
        return {}
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _all_document_ids() -> frozenset[str]:
    # 函数内 import：避免和 ingestion 层形成循环依赖
    from ingestion.chunk_store import load_chunks

    return frozenset(
        str(c.metadata["document_id"])
        for c in load_chunks()
        if c.metadata.get("document_id")
    )


def allowed_documents(tenant_id: str | None) -> set[str] | None:
    """该租户能检索的 document_id 集合。

    返回 None 表示不限制（只有配置了 "*" 才会走到这里）。
    """
    if not tenant_id:
        return set()

    patterns = _rules().get(tenant_id)
    if patterns is None:
        return set()  # 未配置 = 无权限，fail closed

    if "*" in patterns:
        return None

    allowed: set[str] = set()
    all_ids = _all_document_ids()

    for pattern in patterns:
        if pattern.endswith("*"):
            prefix = pattern[:-1]
            allowed.update(i for i in all_ids if i.startswith(prefix))
        else:
            allowed.add(pattern)

    return allowed
