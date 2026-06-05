import logging
import uuid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.chat.models import Message
from app.modules.memory.service import search_user_memories
from app.modules.ai.prompts import get_system_prompt

logger = logging.getLogger(__name__)


async def retrieve_context(
    session: AsyncSession,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    query: str,
    max_history: int = 10,
) -> list[dict]:
    """Retrieve RAG context (semantic vector search on memories table) and chat history.
    
    Returns a list of messages formatted for the LLM provider.
    """
    query_lower = query.lower()
    is_generic_query = any(
        kw in query_lower for kw in [
            "bạn biết gì", "biết gì về", "tài liệu nào", "file nào", 
            "danh sách", "tất cả", "what do you know", "what files", "list"
        ]
    )

    context_lines = []

    if is_generic_query:
        # Fetch all user notes and uploaded files for generic context overview
        from app.modules.memory.service import get_user_memories
        from app.modules.file.service import get_user_files

        all_memories = await get_user_memories(session, user_id)
        all_files = await get_user_files(session, user_id)

        context_lines.append("--- DANH SÁCH TẤT CẢ TÀI LIỆU HIỆN CÓ ---")
        if all_files:
            for f in all_files:
                context_lines.append(f"- File: {f.filename} (Trạng thái: {f.status.value})")
        else:
            context_lines.append("(Không có tài liệu nào)")

        context_lines.append("\n--- DANH SÁCH CÁC GHI NHỚ/KÝ ỨC VỀ NGƯỜI DÙNG ---")
        notes = [m for m in all_memories if m.content_type.value == "note"]
        if notes:
            for note in notes:
                context_lines.append(f"- Ghi nhớ: {note.title}: {note.raw_content}")
        else:
            context_lines.append("(Không có ghi nhớ nào)")
            
    else:
        # Standard vector similarity search
        relevant_memories = await search_user_memories(session, user_id, query, limit=5)
        for mem in relevant_memories:
            source_type = mem.content_type.value
            context_lines.append(f"- [{source_type}] {mem.title}: {mem.raw_content}")
        
    context_text = "\n".join(context_lines) if context_lines else "No relevant context found."
    
    # 2. Build system instruction prompt with context using the prompts module
    system_prompt = get_system_prompt("default_chat", context_text=context_text)
    
    formatted_messages = [{"role": "system", "content": system_prompt}]
    
    # 3. Retrieve recent conversation history
    result = await session.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
    )
    db_messages = result.scalars().all()
    
    # Slice the last N messages
    recent_messages = db_messages[-max_history:] if len(db_messages) > max_history else db_messages
    
    for msg in recent_messages:
        formatted_messages.append({
            "role": msg.role.value,
            "content": msg.content
        })
        
    return formatted_messages
