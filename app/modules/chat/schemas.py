import uuid
from datetime import datetime
from pydantic import BaseModel


class CreateConversationRequest(BaseModel):
    title: str | None = None
    model: str | None = "gemini-2.5-flash"


class UpdateConversationRequest(BaseModel):
    title: str


class ConversationResponse(BaseModel):
    id: uuid.UUID
    title: str | None = None
    model: str | None = None
    created_at: datetime

    class Config:
        from_attributes = True


class MessageResponse(BaseModel):
    id: uuid.UUID
    role: str
    content: str
    created_at: datetime

    class Config:
        from_attributes = True


class SendMessageRequest(BaseModel):
    content: str
    model: str | None = None


class SendMessageResponse(BaseModel):
    message: MessageResponse
    conversation: ConversationResponse
