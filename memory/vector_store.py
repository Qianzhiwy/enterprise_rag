from datetime import datetime, timezone
from uuid import UUID

from psycopg import connect
from pgvector.psycopg import register_vector

from config import POSTGRES_CHECKPOINT_CONNECTION
from ingestion.embedding import embedding_model
from typing import TypedDict


class MemoryRecord(TypedDict):
    id: str
    tenant_id: str
    user_id: str
    type: str
    content: str
    created_at: datetime
    updated_at: datetime


def get_embedding(text: str) -> list[float]:
    return embedding_model.embed_query(text)


def get_connection():
    conn = connect(POSTGRES_CHECKPOINT_CONNECTION)
    register_vector(conn)
    return conn


def insert_memory(
    memory_id: UUID,
    tenant_id: str,
    user_id: str,
    memory_type: str,
    content: str,
    created_at: datetime,
    updated_at: datetime,
) -> None:
    """
    向 PostgreSQL 写入一条长期记忆。

    写入数据库之前，
    会根据 content 计算 embedding。
    """

    embedding = get_embedding(content)

    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO user_memories (
                    id,
                    tenant_id,
                    user_id,
                    type,
                    content,
                    embedding,
                    created_at,
                    updated_at
                )
                VALUES (
                    %s,
                    %s,
                    %s,
                    %s,
                    %s,
                    %s,
                    %s,
                    %s
                )
                """,
                (
                    memory_id,
                    tenant_id,
                    user_id,
                    memory_type,
                    content,
                    embedding,
                    created_at,
                    updated_at,
                ),
            )

        conn.commit()


def update_memory(
    memory_id: UUID,
    tenant_id: str,
    user_id: str,
    content: str,
    updated_at: datetime,
    memory_type: str | None = None,
) -> MemoryRecord:
    """
    更新长期记忆。

    content 发生变化以后，
    必须重新计算 embedding。
    """

    embedding = get_embedding(content)

    with get_connection() as conn:
        with conn.cursor() as cursor:
            if memory_type is None:
                cursor.execute(
                    """
                    UPDATE user_memories
                    SET
                        content = %s,
                        embedding = %s,
                        updated_at = %s
                    WHERE id = %s
                      AND tenant_id = %s
                      AND user_id = %s
                    """,
                    (
                        content,
                        embedding,
                        updated_at,
                        memory_id,
                        tenant_id,
                        user_id,
                    ),
                )
            else:
                cursor.execute(
                    """
                    UPDATE user_memories
                    SET
                        type = %s,
                        content = %s,
                        embedding = %s,
                        updated_at = %s
                    WHERE id = %s
                      AND tenant_id = %s
                      AND user_id = %s
                    """,
                    (
                        memory_type,
                        content,
                        embedding,
                        updated_at,
                        memory_id,
                        tenant_id,
                        user_id,
                    ),
                )

            if cursor.rowcount == 0:
                raise ValueError("Memory 不存在，或不属于当前用户")

        conn.commit()

    return get_memory(
        memory_id=memory_id,
        tenant_id=tenant_id,
        user_id=user_id,
    )


def delete_memory(
    memory_id: UUID,
    tenant_id: str,
    user_id: str,
) -> None:
    """删除长期记忆。按 (tenant_id, user_id) 双条件删除。"""

    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM user_memories
                WHERE id = %s
                  AND tenant_id = %s
                  AND user_id = %s
                """,
                (memory_id, tenant_id, user_id),
            )
            if cursor.rowcount == 0:
                raise ValueError("Memory 不存在，或不属于当前租户/用户")
        conn.commit()


def get_memory(
    memory_id: UUID,
    tenant_id: str,
    user_id: str,
) -> MemoryRecord:
    """
    根据 Memory ID 获取一条 Memory。
    """

    with connect(POSTGRES_CHECKPOINT_CONNECTION) as conn:

        with conn.cursor() as cursor:

            cursor.execute(
                """
                SELECT id, tenant_id, user_id, type, content, created_at, updated_at
                FROM user_memories
                WHERE id = %s
                  AND tenant_id = %s
                  AND user_id = %s
                """,
                (
                    memory_id,
                    tenant_id,
                    user_id,
                ),
            )

            row = cursor.fetchone()

    if row is None:
        raise ValueError("Memory 不存在，" "或 Memory 不属于当前用户")

    return {
        "id": str(row[0]),
        "tenant_id": row[1],
        "user_id": row[2],
        "type": row[3],
        "content": row[4],
        "created_at": row[5],
        "updated_at": row[6],
    }


def list_memories(
    tenant_id: str,
    user_id: str,
) -> list[MemoryRecord]:
    """
    获取当前用户的全部长期记忆。

    主要用于：
    - Memory Manager
    - 调试
    - 管理后台
    """

    with connect(POSTGRES_CHECKPOINT_CONNECTION) as conn:

        with conn.cursor() as cursor:

            cursor.execute(
                """
                SELECT
                    id,
                    tenant_id,
                    user_id,
                    type,
                    content,
                    created_at,
                    updated_at
                FROM user_memories
                WHERE tenant_id = %s AND user_id = %s
                ORDER BY created_at ASC
                """,
                (tenant_id, user_id),
            )

            rows = cursor.fetchall()

    return [
        {
            "id": str(row[0]),
            "tenant_id": row[1],
            "user_id": row[2],
            "type": row[3],
            "content": row[4],
            "created_at": row[5],
            "updated_at": row[6],
        }
        for row in rows
    ]


def search_memories(
    tenant_id: str,
    user_id: str,
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """
    根据用户问题进行长期记忆语义检索。

    使用 pgvector 的 cosine distance。
    distance 越小，表示越相似。
    """

    query_embedding = get_embedding(query)

    with connect(POSTGRES_CHECKPOINT_CONNECTION) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    id,
                    tenant_id,
                    user_id,
                    type,
                    content,
                    created_at,
                    updated_at,
                    embedding <=> %s::vector AS distance
                FROM user_memories
                WHERE tenant_id = %s AND user_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (
                    query_embedding,
                    tenant_id,
                    user_id,
                    query_embedding,
                    top_k,
                ),
            )

            rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "tenant_id": row[1],
            "user_id": row[2],
            "type": row[3],
            "content": row[4],
            "created_at": row[5],
            "updated_at": row[6],
            "distance": float(row[7]),
        }
        for row in rows
    ]
