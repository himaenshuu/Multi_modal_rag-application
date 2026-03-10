from datetime import datetime
from pydantic import BaseModel, ConfigDict
from models.job import JobStage


class ProcessingJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    document_id: str
    user_id: str
    current_stage: JobStage
    stages_completed: dict
    error_message: str | None = None
    celery_task_id: str | None = None
    started_at: datetime
    completed_at: datetime | None = None
