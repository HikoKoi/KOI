"""Tool definitions and execution registry for the AI module.

This module is designed for future extension of function-calling tools
(e.g., memory search, memory save, file chunk retrieval).
"""
import logging
from typing import Any, Callable, Coroutine
from sqlalchemy.ext.asyncio import AsyncSession
import uuid

from app.modules.memory.service import (
    search_user_memories,
    create_user_memory,
    delete_memory as service_delete_memory,
)

logger = logging.getLogger(__name__)

# Registry for tool functions
TOOL_REGISTRY: dict[str, Callable[..., Coroutine[Any, Any, Any]]] = {}

# Declarative tool definitions for LLMs
TOOL_DEFINITIONS = [
    {
        "name": "search_memories",
        "description": "Search the user's personal memories and file chunks using semantic query.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "The search term or topic to look up in memories.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "create_memory",
        "description": "Create a new personal memory (note) containing a fact, reminder, or general information.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "title": {
                    "type": "STRING",
                    "description": "A concise title or summary of the memory.",
                },
                "content": {
                    "type": "STRING",
                    "description": "The full details of the memory or fact.",
                },
                "categories": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": "Optional tags to categorize this memory.",
                },
            },
            "required": ["title", "content"],
        },
    },
    {
        "name": "delete_memory",
        "description": "Delete a specific memory note by its UUID string.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "memory_id": {
                    "type": "STRING",
                    "description": "The unique UUID string of the memory to delete.",
                }
            },
            "required": ["memory_id"],
        },
    },
]


def register_tool(name: str):
    """Decorator to register a tool function."""
    def decorator(func: Callable[..., Coroutine[Any, Any, Any]]):
        TOOL_REGISTRY[name] = func
        return func
    return decorator


@register_tool("search_memories")
async def tool_search_memories(session: AsyncSession, user_id: uuid.UUID, query: str) -> list[dict]:
    memories = await search_user_memories(session, user_id, query, limit=5)
    return [
        {
            "id": str(m.id),
            "title": m.title,
            "content": m.raw_content,
            "type": m.content_type.value,
            "categories": m.categories,
        }
        for m in memories
    ]


@register_tool("create_memory")
async def tool_create_memory(
    session: AsyncSession,
    user_id: uuid.UUID,
    title: str,
    content: str,
    categories: list[str] | None = None,
) -> dict:
    memory = await create_user_memory(session, user_id, title, content, categories)
    await session.commit()
    return {
        "status": "success",
        "id": str(memory.id),
        "title": memory.title,
        "content": memory.raw_content,
        "message": "Memory created successfully",
    }


@register_tool("delete_memory")
async def tool_delete_memory(session: AsyncSession, user_id: uuid.UUID, memory_id: str) -> dict:
    try:
        mem_uuid = uuid.UUID(memory_id)
    except ValueError:
        return {"status": "error", "message": "Invalid memory_id format. Must be UUID."}

    await service_delete_memory(session, mem_uuid, user_id)
    await session.commit()
    return {
        "status": "success",
        "message": f"Memory {memory_id} deleted successfully",
    }


async def execute_tool(
    name: str,
    arguments: dict[str, Any],
    session: AsyncSession,
    user_id: uuid.UUID,
) -> Any:
    """Execute a registered tool by name with arguments."""
    if name not in TOOL_REGISTRY:
        raise ValueError(f"Tool {name} is not registered.")
    
    logger.info(f"Executing tool {name} with arguments: {arguments}")
    try:
        return await TOOL_REGISTRY[name](session=session, user_id=user_id, **arguments)
    except Exception as e:
        logger.error(f"Error executing tool {name}: {e}", exc_info=True)
        return f"Error executing tool: {str(e)}"
