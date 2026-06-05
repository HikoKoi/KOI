import uuid
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.schemas import APIResponse, success
from app.database import get_db
from app.modules.auth.dependencies import get_current_user
from app.modules.memory.schemas import CreateMemoryRequest, MemoryResponse
from app.modules.memory.service import (
    create_user_memory,
    delete_memory,
    get_user_memories,
    search_user_memories,
)
from app.modules.user.models import User

router = APIRouter()


@router.post(
    "",
    response_model=APIResponse[MemoryResponse],
    summary="Save a custom note or fact",
)
async def save_memory(
    body: CreateMemoryRequest,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    db_memory = await create_user_memory(
        session=session,
        user_id=user.id,
        title=body.title,
        content=body.content,
        categories=body.categories,
    )
    return success(
        data=MemoryResponse.model_validate(db_memory).model_dump(),
        message="Memory saved successfully",
    )


@router.get(
    "",
    response_model=APIResponse[list[MemoryResponse]],
    summary="List all memories",
)
async def list_memories(
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    memories = await get_user_memories(session, user.id)
    return success(data=[MemoryResponse.model_validate(m).model_dump() for m in memories])


@router.delete(
    "/{memory_id}",
    response_model=APIResponse[None],
    summary="Delete a memory",
)
async def remove_memory(
    memory_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    await delete_memory(session, memory_id, user.id)
    return success(message="Memory deleted successfully")


@router.get(
    "/search",
    response_model=APIResponse[list[MemoryResponse]],
    summary="Semantic and keyword search memories",
)
async def search_memories(
    query: str = Query(..., min_length=1),
    limit: int = Query(5, ge=1, le=20),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    results = await search_user_memories(session, user.id, query, limit)
    return success(data=[MemoryResponse.model_validate(m).model_dump() for m in results])
