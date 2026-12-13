from typing import Literal
from datetime import datetime

from pydantic import BaseModel, Field

MemoryType = Literal[
    "preference",
    "profile",
    "goal",
    "constraint",
    "other",
]


class MemoryItem(BaseModel):
    id: str = Field(description="长期记忆唯一 ID")

    user_id: str = Field(description="所属用户 ID")

    type: MemoryType = Field(description="长期记忆类型")

    content: str = Field(description="长期记忆内容")

    created_at: datetime = Field(description="创建时间")

    updated_at: datetime = Field(description="最后更新时间")


class MemoryExtractionItem(BaseModel):
    type: MemoryType = Field(description="长期记忆类型")

    content: str = Field(description="需要保存的长期记忆内容")


class MemoryExtractionResult(BaseModel):
    memories: list[MemoryExtractionItem] = Field(description="提取出的长期记忆")


class MemoryAction(BaseModel):
    action: Literal[
        "add",
        "update",
        "ignore",
    ]

    memory_id: str | None = Field(
        default=None, description=("update 时必须填写需要更新的已有记忆 ID")
    )

    content: str | None = Field(
        default=None, description=("add/update 时使用的最新记忆内容")
    )

    type: MemoryType | None = None


class MemoryActionResult(BaseModel):
    actions: list[MemoryAction]
