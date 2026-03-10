import enum
import uuid
from typing import List, TYPE_CHECKING
from sqlalchemy import String, BigInteger, Integer, JSON, ForeignKey, Enum as SQLEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship
from models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from models.user import User
    from models.job import ProcessingJob


class DocumentModality(str, enum.Enum):
    PDF = "pdf"
    URL = "url"
    RESEARCH_PAPER = "research_paper"
    IMAGE = "image"
    CODE = "code"
    SPREADSHEET = "spreadsheet"


class DocumentStatus(str, enum.Enum):
    UPLOADING = "uploading"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class Document(Base, TimestampMixin):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    modality: Mapped[DocumentModality] = mapped_column(
        SQLEnum(DocumentModality, values_callable=lambda x: [e.value for e in x]),
        nullable=False
    )
    status: Mapped[DocumentStatus] = mapped_column(
        SQLEnum(DocumentStatus, values_callable=lambda x: [e.value for e in x]),
        default=DocumentStatus.UPLOADING,
        nullable=False
    )
    s3_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    source_url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    mime_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    qdrant_point_ids: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    user: Mapped["User"] = relationship(back_populates="documents")
    jobs: Mapped[List["ProcessingJob"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        lazy="selectin"
    )
