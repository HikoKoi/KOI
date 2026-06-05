import uuid
from datetime import datetime
from pydantic import BaseModel


class FileResponse(BaseModel):
    id: uuid.UUID
    filename: str
    content_type: str
    size: int
    status: str
    created_at: datetime

    class Config:
        from_attributes = True
