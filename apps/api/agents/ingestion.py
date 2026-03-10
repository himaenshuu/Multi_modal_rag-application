import asyncio
import time
from datetime import datetime
from typing import Any
from sqlalchemy import select
from core.celery_app import celery_app
from core.database import AsyncSessionLocal
from core.redis import publish_stream_event
from models.document import Document, DocumentStatus, DocumentModality
from models.job import ProcessingJob, JobStage
from models.user import User
from services.s3 import download_file_bytes
from services.chunker import (
    parse_and_chunk_pdf,
    parse_and_chunk_url,
    parse_and_chunk_research_paper,
    parse_and_chunk_image,
    parse_and_chunk_code,
    parse_and_chunk_spreadsheet,
)
from services.embeddings import embed_texts
from services.qdrant import upsert_points


async def _run_ingestion_pipeline(document_id: str, job_id: str) -> dict[str, Any]:
    async with AsyncSessionLocal() as db:
        # Load Document & Job
        doc_stmt = select(Document).where(Document.id == document_id)
        job_stmt = select(ProcessingJob).where(ProcessingJob.id == job_id)
        
        doc_res = await db.execute(doc_stmt)
        doc = doc_res.scalar_one_or_none()
        
        job_res = await db.execute(job_stmt)
        job = job_res.scalar_one_or_none()
        
        if not doc or not job:
            raise ValueError(f"Document {document_id} or Job {job_id} not found.")

        stream_key = f"job:{job_id}"
        stages_completed = dict(job.stages_completed or {})

        try:
            # 1. PARSING STAGE
            job.current_stage = JobStage.PARSING
            doc.status = DocumentStatus.PROCESSING
            await db.commit()
            
            await publish_stream_event(stream_key, "job_stage", {
                "stage": JobStage.PARSING.value,
                "status": "started",
                "document_id": document_id,
            })
            
            t0 = time.time()
            chunks: list[dict[str, Any]] = []
            
            if doc.modality == DocumentModality.URL:
                chunks = parse_and_chunk_url(doc.source_url or "", doc.title)
            else:
                file_bytes = download_file_bytes(doc.s3_key or "")
                
                if doc.modality == DocumentModality.PDF:
                    chunks = parse_and_chunk_pdf(file_bytes, doc.title)
                elif doc.modality == DocumentModality.RESEARCH_PAPER:
                    chunks = parse_and_chunk_research_paper(file_bytes, doc.title)
                elif doc.modality == DocumentModality.IMAGE:
                    chunks = parse_and_chunk_image(file_bytes, doc.mime_type or "image/png", doc.title)
                elif doc.modality == DocumentModality.CODE:
                    chunks = parse_and_chunk_code(file_bytes, doc.title)
                elif doc.modality == DocumentModality.SPREADSHEET:
                    chunks = parse_and_chunk_spreadsheet(file_bytes, doc.mime_type or "text/csv", doc.title)

            parse_duration = int((time.time() - t0) * 1000)
            stages_completed[JobStage.PARSING.value] = {
                "duration_ms": parse_duration,
                "completed_at": datetime.utcnow().isoformat(),
            }
            job.stages_completed = stages_completed
            await db.commit()

            await publish_stream_event(stream_key, "job_stage", {
                "stage": JobStage.PARSING.value,
                "status": "completed",
                "duration_ms": parse_duration,
            })

            # 2. CHUNKING STAGE
            t0 = time.time()
            job.current_stage = JobStage.CHUNKING
            await db.commit()

            await publish_stream_event(stream_key, "job_stage", {
                "stage": JobStage.CHUNKING.value,
                "status": "started",
            })

            # Attach common metadata to each chunk
            for chunk in chunks:
                chunk["user_id"] = doc.user_id
                chunk["document_id"] = doc.id
                chunk["modality"] = doc.modality.value
                chunk["source_title"] = doc.title

            chunk_duration = int((time.time() - t0) * 1000)
            stages_completed[JobStage.CHUNKING.value] = {
                "duration_ms": chunk_duration,
                "chunk_count": len(chunks),
                "completed_at": datetime.utcnow().isoformat(),
            }
            job.stages_completed = stages_completed
            await db.commit()

            await publish_stream_event(stream_key, "job_stage", {
                "stage": JobStage.CHUNKING.value,
                "status": "completed",
                "chunk_count": len(chunks),
                "duration_ms": chunk_duration,
            })

            # 3. EMBEDDING & INDEXING STAGES
            t0 = time.time()
            job.current_stage = JobStage.EMBEDDING
            await db.commit()

            await publish_stream_event(stream_key, "job_stage", {
                "stage": JobStage.EMBEDDING.value,
                "status": "started",
            })

            texts_to_embed = [c["content"] for c in chunks]
            vectors = embed_texts(texts_to_embed)

            embed_duration = int((time.time() - t0) * 1000)
            stages_completed[JobStage.EMBEDDING.value] = {
                "duration_ms": embed_duration,
                "vector_count": len(vectors),
                "completed_at": datetime.utcnow().isoformat(),
            }
            job.stages_completed = stages_completed
            await db.commit()

            await publish_stream_event(stream_key, "job_stage", {
                "stage": JobStage.EMBEDDING.value,
                "status": "completed",
                "duration_ms": embed_duration,
            })

            # INDEXING
            t0 = time.time()
            job.current_stage = JobStage.INDEXING
            await db.commit()

            await publish_stream_event(stream_key, "job_stage", {
                "stage": JobStage.INDEXING.value,
                "status": "started",
            })

            point_ids = upsert_points(vectors=vectors, payloads=chunks)

            index_duration = int((time.time() - t0) * 1000)
            stages_completed[JobStage.INDEXING.value] = {
                "duration_ms": index_duration,
                "point_count": len(point_ids),
                "completed_at": datetime.utcnow().isoformat(),
            }

            # 4. COMPLETE
            job.current_stage = JobStage.COMPLETE
            job.completed_at = datetime.utcnow()
            job.stages_completed = stages_completed

            doc.status = DocumentStatus.INDEXED
            doc.chunk_count = len(chunks)
            doc.qdrant_point_ids = point_ids

            # Update User storage quota used
            user_stmt = select(User).where(User.id == doc.user_id)
            user_res = await db.execute(user_stmt)
            user = user_res.scalar_one_or_none()
            if user and doc.file_size_bytes:
                user.storage_used_bytes += doc.file_size_bytes

            await db.commit()

            await publish_stream_event(stream_key, "job_stage", {
                "stage": JobStage.COMPLETE.value,
                "status": "completed",
                "total_chunks": len(chunks),
            })
            await publish_stream_event(stream_key, "complete", {
                "document_id": document_id,
                "chunk_count": len(chunks),
            })

            return {"status": "success", "chunk_count": len(chunks)}

        except Exception as err:
            job.current_stage = JobStage.COMPLETE
            job.error_message = str(err)
            doc.status = DocumentStatus.FAILED
            await db.commit()

            await publish_stream_event(stream_key, "error", {"message": str(err)})
            raise


@celery_app.task(bind=True, name="agents.ingestion.process_document_task", max_retries=3)
def process_document_task(self, document_id: str, job_id: str):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(_run_ingestion_pipeline(document_id, job_id))
    finally:
        loop.close()
