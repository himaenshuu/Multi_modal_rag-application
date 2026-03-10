import asyncio
from typing import Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from models.document import Document, DocumentModality, DocumentStatus
from models.job import ProcessingJob, JobStage
from models.chat import ChatSession, ChatMessage
from agents.ingestion import process_document_task, _run_ingestion_pipeline
from agents.retrieval import retrieve_context
from agents.generation import stream_rag_response


async def dispatch_ingestion_job(
    document: Document,
    db: AsyncSession,
    async_mode: bool = True
) -> ProcessingJob:
    job = ProcessingJob(
        document_id=document.id,
        user_id=document.user_id,
        current_stage=JobStage.UPLOAD,
        stages_completed={},
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    if async_mode:
        try:
            task = process_document_task.delay(document.id, job.id)
            job.celery_task_id = task.id
            await db.commit()
        except Exception as e:
            # Fallback to in-process async background task if Celery broker is unavailable locally
            print(f"Celery dispatch failed ({str(e)}). Running in-process.")
            asyncio.create_task(_run_ingestion_pipeline(document.id, job.id))
    else:
        await _run_ingestion_pipeline(document.id, job.id)

    return job


async def handle_rag_query(
    query: str,
    user_id: str,
    session_id: str,
    document_ids: list[str] | None,
    top_k: int,
    db: AsyncSession,
) -> None:
    # 1. Fetch or create chat session
    session_stmt = select(ChatSession).where(ChatSession.id == session_id)
    session_res = await db.execute(session_stmt)
    chat_session = session_res.scalar_one_or_none()

    if not chat_session:
        chat_session = ChatSession(
            id=session_id,
            user_id=user_id,
            title=query[:50],
            document_ids=document_ids,
        )
        db.add(chat_session)
        await db.commit()

    # Save user message
    user_msg = ChatMessage(
        session_id=session_id,
        role="user",
        content=query,
    )
    db.add(user_msg)
    await db.commit()

    # 2. Retrieve relevant context
    chunks = retrieve_context(
        query=query,
        user_id=user_id,
        document_ids=document_ids,
        top_k=top_k,
    )

    # 3. Stream generation
    await stream_rag_response(
        query=query,
        chunks=chunks,
        chat_history=[],
        session_id=session_id,
        db=db,
    )
