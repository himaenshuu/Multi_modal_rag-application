from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field
from models.document import DocumentModality


class RetrievedChunkSchema(BaseModel):
    point_id: str
    score: float
    document_id: str
    source_title: str
    modality: DocumentModality
    chunk_index: int
    content: str
    page_number: int | None = None
    section: str | None = None
    file_path: str | None = None
    language: str | None = None
    row_range: str | None = None


class RAGQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    document_ids: list[str] | None = None
    top_k: int = Field(default=8, ge=1, le=25)


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    role: str
    content: str
    retrieved_chunks: list[dict] | None = None
    model_used: str | None = None
    token_count: int | None = None
    latency_ms: int | None = None
    created_at: datetime


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    title: str
    document_ids: list[str] | None = None
    created_at: datetime
    messages: list[ChatMessageResponse] = []
