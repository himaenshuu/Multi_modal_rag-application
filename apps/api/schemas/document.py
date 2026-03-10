from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field
from models.document import DocumentModality, DocumentStatus


class PresignedUploadRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    modality: DocumentModality
    file_size_bytes: int = Field(gt=0, le=52_428_800)
    mime_type: str = Field(min_length=3, max_length=100)


class PresignedUploadResponse(BaseModel):
    document_id: str
    upload_url: str
    s3_key: str
    expires_in_seconds: int


class URLIngestRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    url: str = Field(min_length=5, max_length=2048)


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    title: str
    modality: DocumentModality
    status: DocumentStatus
    s3_key: str | None = None
    source_url: str | None = None
    file_size_bytes: int | None = None
    mime_type: str | None = None
    chunk_count: int
    metadata_json: dict | None = None
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
