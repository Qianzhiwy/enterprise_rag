from memory.manager import (
    decide_memory_actions,
)

from schemas.memory import (
    MemoryItem,
    MemoryExtractionItem,
)

existing = [
    # MemoryItem(
    #     id="memory-001",
    #     type="preference",
    #     content="用户偏好中文回答",
    #     created_at="2026-09-18T00:00:00+00:00",
    #     updated_at="2026-09-18T00:00:00+00:00",
    # )
]

new = [
    MemoryExtractionItem(
        type="preference",
        content="用户正在学习 LangGraph",
    )
]

result = decide_memory_actions(
    existing_memories=existing,
    new_memories=new,
)

print(result)
