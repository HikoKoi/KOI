import uuid
from datetime import datetime
from pydantic import BaseModel


class CreateMemoryRequest(BaseModel):
    title: str
    content: str
    categories: list[str] | None = None


class MemoryResponse(BaseModel):
    id: uuid.UUID
    title: str
    raw_content: str
    content_type: str
    categories: list[str]
    source_file_id: uuid.UUID | None = None
    created_at: datetime
    score: float | None = None

    class Config:
        from_attributes = True
