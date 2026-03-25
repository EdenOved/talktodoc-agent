from typing import Literal
from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunks_created: int
    status: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)
    document_id: str | None = None


class SearchResultItem(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    content: str
    page_number: int | None = None
    score: float


class SearchResponse(BaseModel):
    query: str
    top_k: int
    results: list[SearchResultItem]
    status: str


class AgentRunRequest(BaseModel):
    query: str = Field(..., min_length=3)
    document_id: str | None = None


class SourceReference(BaseModel):
    document_id: str
    chunk_id: str
    page_number: int | None = None


class AgentResult(BaseModel):
    type: Literal["answer", "summary", "action_items", "comparison"]
    content: str


class AgentRunResponse(BaseModel):
    run_id: str
    intent: str
    result: AgentResult
    sources: list[SourceReference]
    tools_used: list[str]
    status: str

class SlackSendRequest(BaseModel):
    include_sources: bool = True
    send_mode: str = "summary"


class SlackSendResponse(BaseModel):
    run_id: str
    sent: bool
    status: str
    detail: str