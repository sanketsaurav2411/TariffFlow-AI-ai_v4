from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    filters: dict[str, Any] | None = None
    conversation_id: str | None = None
    mode: Literal["agent", "rag"] | None = None
    file_paths: list[str] = Field(default_factory=list)


class SourceDocument(BaseModel):
    id: str | None = None
    content: str | None = None
    score: float | None = None
    metadata: dict[str, Any] | None = None


class QueryResponse(BaseModel):
    answer: str
    query: str
    mode: str = "agent"
    conversation_id: str | None = None
    classification: dict[str, Any] | None = None
    active_product_profile: dict[str, Any] = Field(default_factory=dict)
    document_context: dict[str, Any] | None = None
    needs_clarification: bool = False
    blocked_by_harness: bool = False
    evidence_summary: dict[str, Any] | None = None
