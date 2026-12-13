from datetime import datetime, timezone
from uuid import uuid4

from memory.vector_store import (
    save_memory_embedding,
    search_memories,
)

USER_ID = "memory_test_user"


def now():
    return datetime.now(timezone.utc)


def main():
    memories = [
        (
            "preference",
            "用户希望代码示例优先使用 Python。",
        ),
        (
            "goal",
            "用户正在学习 LangChain 和 Agent 开发。",
        ),
        (
            "profile",
            "用户有 Android 开发经验。",
        ),
    ]

    for memory_type, content in memories:
        timestamp = now()

        save_memory_embedding(
            memory_id=uuid4(),
            user_id=USER_ID,
            memory_type=memory_type,
            content=content,
            created_at=timestamp,
            updated_at=timestamp,
        )

    results = search_memories(
        user_id=USER_ID,
        query="以后写代码使用什么语言比较合适？",
        top_k=3,
    )

    print()
    print("=" * 80)
    print("Memory Search Result")
    print("=" * 80)

    for index, result in enumerate(results, start=1):
        print()
        print(f"Result {index}")
        print("Content:", result["content"])
        print("Distance:", result["distance"])


if __name__ == "__main__":
    main()
