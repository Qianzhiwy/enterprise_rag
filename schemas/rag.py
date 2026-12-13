from pydantic import BaseModel, Field
from typing import Literal
from typing import TypedDict


class CitationSource(TypedDict):
    index: int
    knowledge_id: str
    document_id: str
    chunk_id: str
    file_name: str
    score: float


class RAGEvidence(TypedDict):
    status: Literal[
        "success",
        "no_results",
        "error",
    ]
    context: str
    citations: list[CitationSource]
    error: str | None


class RAGAnswer(BaseModel):
    answer: str = Field(description="基于知识库生成的最终答案")

    citation_ids: list[int] = Field(
        description=(
            "答案所依据的知识库来源编号。" "编号必须来自 Context 中提供的来源编号。"
        )
    )
