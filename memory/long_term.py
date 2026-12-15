import json
import uuid

from pathlib import Path
from datetime import datetime, timezone
from pathlib import Path

from memory.vector_store import (
    insert_memory,
    list_memories,
    update_memory as update_memory_record,
    delete_memory as delete_memory_record,
)
from schemas.memory import MemoryItem, MemoryType

BASE_DIR = Path(__file__).resolve().parent.parent

MEMORY_DIR = BASE_DIR / "memory_data"

MEMORY_FILE = MEMORY_DIR / "long_term.json"


def now_utc() -> datetime:
    """
    获取当前 UTC 时间。

    当前 MemoryItem 的 created_at / updated_at
    """
    return datetime.now(timezone.utc)


def add_memory(
    tenant_id: str,
    user_id: str,
    memory_type: MemoryType,
    content: str,
) -> MemoryItem:
    """
    新增一条长期记忆。

    ID 和时间由业务代码生成，
    不由 LLM 决定。
    """

    memory = MemoryItem(
        id=str(uuid.uuid4()),
        user_id=user_id,
        type=memory_type,
        content=content,
        created_at=now_utc(),
        updated_at=now_utc(),
    )

    insert_memory(
        memory_id=uuid.UUID(memory.id),
        tenant_id=tenant_id,
        user_id=memory.user_id,
        memory_type=memory.type,
        content=memory.content,
        created_at=memory.created_at,
        updated_at=memory.updated_at,
    )

    return memory


def update_memory(
    tenant_id: str,
    user_id: str,
    memory_id: str,
    content: str,
    memory_type: MemoryType | None = None,
) -> MemoryItem:
    """
    更新已有长期记忆。

    更新 content 时，
    vector_store 会重新计算 embedding。
    """

    updated_at = now_utc()

    updated_memory = update_memory_record(
        memory_id=uuid.UUID(memory_id),
        tenant_id=tenant_id,
        user_id=user_id,
        content=content,
        memory_type=memory_type,
        updated_at=updated_at,
    )

    return MemoryItem.model_validate(updated_memory)


def delete_memory(
    tenant_id: str,
    user_id: str,
    memory_id: str,
) -> None:
    """
    删除指定用户的一条长期记忆。
    """

    delete_memory_record(
        memory_id=uuid.UUID(memory_id),
        tenant_id=tenant_id,
        user_id=user_id,
    )


def get_user_memories(
    tenant_id: str,
    user_id: str,
) -> list[MemoryItem]:
    records = list_memories(tenant_id, user_id)

    return [MemoryItem.model_validate(record) for record in records]
