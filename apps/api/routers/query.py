import json
import uuid
import asyncio
from typing import AsyncGenerator
from fastapi import APIRouter, HTTPException, Query as FastAPIQuery
from fastapi.responses import StreamingResponse
from sqlalchemy import select, desc
from deps import CurrentUserDep, DbSessionDep
from schemas.query import RAGQueryRequest, ChatSessionResponse, ChatMessageResponse
from models.chat import ChatSession, ChatMessage
from core.redis import stream_events
from agents.orchestrator import handle_rag_query

router = APIRouter(prefix="/query", tags=["query"])


@router.post("/ask")
async def execute_query(
    req: RAGQueryRequest,
    current_user: CurrentUserDep,
    db: DbSessionDep,
) -> dict[str, str]:
    session_id = req.session_id or str(uuid.uuid4())
    
    # Launch RAG pipeline in background task
    asyncio.create_task(
        handle_rag_query(
            query=req.query,
            user_id=current_user.id,
            session_id=session_id,
            document_ids=req.document_ids,
            top_k=req.top_k,
            db=db,
        )
    )

    return {
        "status": "processing",
        "session_id": session_id,
        "stream_url": f"/api/query/stream/{session_id}",
    }


@router.get("/stream/{session_id}")
async def stream_query_events(session_id: str) -> StreamingResponse:
    stream_key = f"chat:{session_id}"

    async def event_generator() -> AsyncGenerator[str, None]:
        async for event in stream_events(stream_key):
            event_type = event.get("type", "message")
            event_data = json.dumps(event.get("data", {}))
            yield f"event: {event_type}\ndata: {event_data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@router.get("/sessions", response_model=list[ChatSessionResponse])
async def list_sessions(
    current_user: CurrentUserDep,
    db: DbSessionDep,
) -> list[ChatSessionResponse]:
    stmt = (
        select(ChatSession)
        .where(ChatSession.user_id == current_user.id)
        .order_by(desc(ChatSession.created_at))
        .limit(20)
    )
    res = await db.execute(stmt)
    sessions = res.scalars().all()
    return [ChatSessionResponse.model_validate(s) for s in sessions]


@router.get("/sessions/{session_id}", response_model=ChatSessionResponse)
async def get_session(
    session_id: str,
    current_user: CurrentUserDep,
    db: DbSessionDep,
) -> ChatSessionResponse:
    stmt = select(ChatSession).where(
        ChatSession.id == session_id,
        ChatSession.user_id == current_user.id
    )
    res = await db.execute(stmt)
    session = res.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return ChatSessionResponse.model_validate(session)
