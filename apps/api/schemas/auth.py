from datetime import datetime
from pydantic import BaseModel, ConfigDict


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    name: str
    avatar_url: str | None = None
    provider: str
    storage_used_bytes: int
    storage_quota_bytes: int
    created_at: datetime
