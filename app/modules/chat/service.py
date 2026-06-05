import uuid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.modules.chat.models import Conversation, Message, MessageRole


async def create_conversation(
    session: AsyncSession,
    user_id: uuid.UUID,
    title: str | None = None,
    model: str | None = "gemini-2.5-flash",
) -> Conversation:
    conv = Conversation(
        user_id=user_id,
        title=title or "New Conversation",
        model=model,
    )
    session.add(conv)
    await session.flush()
    await session.refresh(conv)
    return conv


async def get_conversation(
    session: AsyncSession,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID,
) -> Conversation:
    result = await session.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    conv = result.scalar_one_or_none()
    if not conv:
        raise NotFoundError("Conversation not found")
    return conv


async def get_user_conversations(
    session: AsyncSession,
    user_id: uuid.UUID,
) -> list[Conversation]:
    result = await session.execute(
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.created_at.desc())
    )
    return list(result.scalars().all())


async def save_message(
    session: AsyncSession,
    conversation_id: uuid.UUID,
    role: MessageRole,
    content: str,
) -> Message:
    msg = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
    )
    session.add(msg)
    await session.flush()
    await session.refresh(msg)
    return msg


async def get_conversation_messages(
    session: AsyncSession,
    conversation_id: uuid.UUID,
) -> list[Message]:
    result = await session.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
    )
    return list(result.scalars().all())


async def delete_conversation(
    session: AsyncSession,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID,
):
    conv = await get_conversation(session, conversation_id, user_id)
    await session.delete(conv)
