import logging
import uuid
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.schemas import APIResponse, success
from app.database import get_db
from app.modules.ai.context import retrieve_context
from app.modules.auth.dependencies import get_current_user
from app.modules.chat.models import MessageRole, Conversation
from app.modules.chat.schemas import (
    ConversationResponse,
    CreateConversationRequest,
    MessageResponse,
    SendMessageRequest,
    SendMessageResponse,
    UpdateConversationRequest,
)
from app.modules.chat.service import (
    create_conversation,
    delete_conversation,
    get_conversation,
    get_conversation_messages,
    get_user_conversations,
    save_message,
)
from app.modules.user.models import User

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/sessions",
    status_code=201,
    response_model=APIResponse[ConversationResponse],
    summary="Create a chat session",
)
async def create_session(
    body: CreateConversationRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    conv = await create_conversation(session, user.id, title=body.title, model=body.model)
    return success(data=ConversationResponse.model_validate(conv).model_dump())


@router.get(
    "/sessions",
    response_model=APIResponse[list[ConversationResponse]],
    summary="List all chat sessions",
)
async def list_sessions(
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    sessions = await get_user_conversations(session, user.id)
    return success(data=[ConversationResponse.model_validate(s).model_dump() for s in sessions])


@router.delete(
    "/sessions/{conversation_id}",
    response_model=APIResponse[None],
    summary="Delete a chat session",
)
async def remove_session(
    conversation_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    await delete_conversation(session, conversation_id, user.id)
    return success(message="Conversation deleted successfully")


@router.get(
    "/sessions/{conversation_id}/messages",
    response_model=APIResponse[list[MessageResponse]],
    summary="Get chat history",
)
async def get_messages(
    conversation_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    await get_conversation(session, conversation_id, user.id)
    messages = await get_conversation_messages(session, conversation_id)
    return success(data=[MessageResponse.model_validate(m).model_dump() for m in messages])


@router.post(
    "/sessions/{conversation_id}/messages",
    response_model=APIResponse[SendMessageResponse],
    summary="Send message (non-streaming)",
)
async def send_message_sync(
    conversation_id: uuid.UUID,
    body: SendMessageRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    conv = await get_conversation(session, conversation_id, user.id)

    # 1. Save user message
    await save_message(session, conversation_id, MessageRole.user, body.content)

    # 2. Retrieve RAG context & format messages payload
    messages_payload = await retrieve_context(session, user.id, conversation_id, body.content)

    # 3. Call LLM (Gemini) with fallback support
    from app.modules.ai.providers import generate_response
    reply, actual_model = await generate_response(messages_payload, model_name=conv.model or "gemini-2.5-flash")

    # 4. Save assistant reply & update model if switched
    if conv.model != actual_model:
        conv.model = actual_model
    assistant_msg = await save_message(session, conversation_id, MessageRole.assistant, reply)

    # 5. Auto update conversation title on first exchange
    if conv.title == "New Conversation" or not conv.title:
        conv.title = (body.content[:50] + "...") if len(body.content) > 50 else body.content

    return success(
        data=SendMessageResponse(
            message=MessageResponse.model_validate(assistant_msg),
            conversation=ConversationResponse.model_validate(conv),
        ).model_dump()
    )


@router.post(
    "/sessions/{conversation_id}/messages/stream",
    summary="Send message (SSE streaming)",
)
async def send_message_stream(
    conversation_id: uuid.UUID,
    body: SendMessageRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    conv = await get_conversation(session, conversation_id, user.id)

    # 1. Save user message
    await save_message(session, conversation_id, MessageRole.user, body.content)

    # 2. Retrieve RAG context & format messages payload
    messages_payload = await retrieve_context(session, user.id, conversation_id, body.content)

    # 3. Stream Generator
    async def sse_generator():
        from app.modules.ai.providers import generate_response_stream
        import json
        
        full_reply = ""
        actual_model = conv.model or "gemini-2.5-flash"
        try:
            # Send connection established frame
            yield f"data: {json.dumps({'type': 'chunk', 'text': ''})}\n\n"
            
            # Call Gemini stream with fallback support
            stream = generate_response_stream(messages_payload, model_name=actual_model)
            async for event in stream:
                if event["type"] == "chunk":
                    full_reply += event["text"]
                    yield f"data: {json.dumps({'type': 'chunk', 'text': event['text']})}\n\n"
                elif event["type"] == "model_switched":
                    actual_model = event["to"]
                    yield f"data: {json.dumps(event)}\n\n"
                elif event["type"] == "meta":
                    actual_model = event["model"]

            # Stream finished cleanly: open a fresh async db session to persist message
            # and avoid long transaction locks during streaming.
            from app.database import async_session
            async with async_session() as gen_session:
                await save_message(gen_session, conversation_id, MessageRole.assistant, full_reply)
                
                # Fetch conversation inside new session to update safely
                result = await gen_session.execute(
                    select(Conversation).where(Conversation.id == conversation_id)
                )
                gen_conv = result.scalar_one_or_none()
                if gen_conv:
                    if gen_conv.model != actual_model:
                        gen_conv.model = actual_model
                    if gen_conv.title == "New Conversation" or not gen_conv.title:
                        gen_conv.title = body.content[:50] + "..." if len(body.content) > 50 else body.content
                    await gen_session.commit()

            yield f"data: {json.dumps({'type': 'done', 'model': actual_model})}\n\n"

        except Exception as e:
            logger.error(f"Error in SSE chat stream: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")
