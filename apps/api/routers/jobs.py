import json
from typing import AsyncGenerator
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from deps import CurrentUserDep, DbSessionDep
from models.job import ProcessingJob
from schemas.job import ProcessingJobResponse
from core.redis import stream_events

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=ProcessingJobResponse)
async def get_job_status(
    job_id: str,
    current_user: CurrentUserDep,
    db: DbSessionDep,
) -> ProcessingJobResponse:
    stmt = select(ProcessingJob).where(
        ProcessingJob.id == job_id,
        ProcessingJob.user_id == current_user.id
    )
    res = await db.execute(stmt)
    job = res.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return ProcessingJobResponse.model_validate(job)


@router.get("/{job_id}/stream")
async def stream_job_progress(job_id: str) -> StreamingResponse:
    stream_key = f"job:{job_id}"

    async def event_generator() -> AsyncGenerator[str, None]:
        async for event in stream_events(stream_key):
            event_type = event.get("type", "stage_update")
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
