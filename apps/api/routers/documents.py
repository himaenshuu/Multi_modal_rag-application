import os
import re
import uuid
from typing import Annotated
from fastapi import APIRouter, HTTPException, status, Query, UploadFile, File
from sqlalchemy import select, func, desc
from deps import CurrentUserDep, DbSessionDep
from models.document import Document, DocumentModality, DocumentStatus
from schemas.document import (
    PresignedUploadRequest,
    PresignedUploadResponse,
    URLIngestRequest,
    DocumentResponse,
    DocumentListResponse,
)
from services.s3 import generate_presigned_upload_url, save_local_file_bytes
from services.qdrant import delete_document_points
from agents.orchestrator import dispatch_ingestion_job

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload-url", response_model=PresignedUploadResponse)
async def request_upload_url(
    req: PresignedUploadRequest,
    current_user: CurrentUserDep,
    db: DbSessionDep,
) -> PresignedUploadResponse:
    # Check quota
    if current_user.storage_used_bytes + req.file_size_bytes > current_user.storage_quota_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Storage quota exceeded (500 MB limit). Please delete existing files.",
        )

    doc_id = str(uuid.uuid4())
    sanitized_title = re.sub(r'[^\w\.-]', '_', os.path.basename(req.title)) or "unnamed_file"
    s3_key = f"users/{current_user.id}/docs/{doc_id}/{sanitized_title}"

    # Generate presigned PUT URL
    upload_url = generate_presigned_upload_url(s3_key=s3_key, mime_type=req.mime_type)

    # Pre-create Document record
    doc = Document(
        id=doc_id,
        user_id=current_user.id,
        title=req.title,
        modality=req.modality,
        status=DocumentStatus.UPLOADING,
        s3_key=s3_key,
        file_size_bytes=req.file_size_bytes,
        mime_type=req.mime_type,
    )
    db.add(doc)
    await db.commit()

    return PresignedUploadResponse(
        document_id=doc_id,
        upload_url=upload_url,
        s3_key=s3_key,
        expires_in_seconds=300,
    )


@router.post("/{document_id}/complete-upload", response_model=DocumentResponse)
async def complete_upload(
    document_id: str,
    current_user: CurrentUserDep,
    db: DbSessionDep,
) -> DocumentResponse:
    stmt = select(Document).where(
        Document.id == document_id,
        Document.user_id == current_user.id
    )
    res = await db.execute(stmt)
    doc = res.scalar_one_or_none()

    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Dispatch ingestion agent pipeline
    await dispatch_ingestion_job(document=doc, db=db, async_mode=True)
    return DocumentResponse.model_validate(doc)


@router.post("/ingest-url", response_model=DocumentResponse)
async def ingest_web_url(
    req: URLIngestRequest,
    current_user: CurrentUserDep,
    db: DbSessionDep,
) -> DocumentResponse:
    doc_id = str(uuid.uuid4())
    doc = Document(
        id=doc_id,
        user_id=current_user.id,
        title=req.title,
        modality=DocumentModality.URL,
        status=DocumentStatus.UPLOADING,
        source_url=req.url,
    )
    db.add(doc)
    await db.commit()

    await dispatch_ingestion_job(document=doc, db=db, async_mode=True)
    return DocumentResponse.model_validate(doc)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    current_user: CurrentUserDep,
    db: DbSessionDep,
    modality: Annotated[DocumentModality | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    stmt = select(Document).where(Document.user_id == current_user.id)
    if modality:
        stmt = stmt.where(Document.modality == modality)

    total_stmt = select(func.count()).select_from(stmt.subquery())
    total_res = await db.execute(total_stmt)
    total = total_res.scalar() or 0

    stmt = stmt.order_by(desc(Document.created_at)).offset(offset).limit(limit)
    res = await db.execute(stmt)
    items = res.scalars().all()

    return DocumentListResponse(
        items=[DocumentResponse.model_validate(i) for i in items],
        total=total,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    current_user: CurrentUserDep,
    db: DbSessionDep,
) -> DocumentResponse:
    stmt = select(Document).where(
        Document.id == document_id,
        Document.user_id == current_user.id
    )
    res = await db.execute(stmt)
    doc = res.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentResponse.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    current_user: CurrentUserDep,
    db: DbSessionDep,
) -> None:
    stmt = select(Document).where(
        Document.id == document_id,
        Document.user_id == current_user.id
    )
    res = await db.execute(stmt)
    doc = res.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # 1. Delete Qdrant vectors
    delete_document_points(document_id=doc.id, user_id=current_user.id)

    # 2. Reclaim user quota
    if doc.file_size_bytes and current_user.storage_used_bytes >= doc.file_size_bytes:
        current_user.storage_used_bytes -= doc.file_size_bytes

    # 3. Delete Document record
    await db.delete(doc)
    await db.commit()


@router.post("/dev-upload")
async def dev_upload_file(
    key: Annotated[str, Query()],
    file: UploadFile = File(...),
) -> dict[str, str]:
    """Local fallback endpoint for direct file upload in local development mode"""
    content = await file.read()
    save_local_file_bytes(key, content)
    return {"status": "uploaded", "key": key}
