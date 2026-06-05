import logging
import uuid
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.modules.ai.embedding import generate_embedding
from app.modules.memory.models import Memory, MemoryContentType

logger = logging.getLogger(__name__)


async def create_file_chunk_memory(
    session: AsyncSession,
    user_id: uuid.UUID,
    filename: str,
    chunk_index: int,
    chunk_text: str,
    file_id: uuid.UUID,
    embedding: list[float] | None = None,
) -> Memory:
    """Creates a memory chunk for a parsed file, using the pre-generated batch vector embedding."""
    if embedding is None:
        logger.warning(f"No pre-generated embedding provided for chunk {chunk_index} of {filename}.")

    memory = Memory(
        user_id=user_id,
        title=f"{filename} (Chunk {chunk_index})",
        raw_content=chunk_text,
        content_type=MemoryContentType.file,
        categories=["file"],
        embedding=embedding,
        source_file_id=file_id,
    )
    session.add(memory)
    # We do NOT commit here, as it's typically part of a larger file processing transaction
    return memory


async def create_user_memory(
    session: AsyncSession,
    user_id: uuid.UUID,
    title: str,
    content: str,
    categories: list[str] | None = None,
) -> Memory:
    """Creates a user fact/note memory, generating its vector embedding."""
    embedding = None
    try:
        # Combine title and content to generate a rich embedding
        embedding = await generate_embedding(f"{title} {content}", input_type="document")
    except Exception as e:
        logger.warning(f"Could not generate embedding for user memory '{title}': {e}")

    memory = Memory(
        user_id=user_id,
        title=title,
        raw_content=content,
        content_type=MemoryContentType.note,
        categories=categories or ["general"],
        embedding=embedding,
    )
    session.add(memory)
    await session.flush()
    await session.refresh(memory)
    return memory


async def get_user_memories(session: AsyncSession, user_id: uuid.UUID) -> list[Memory]:
    result = await session.execute(
        select(Memory)
        .where(Memory.user_id == user_id, Memory.is_deleted == False)
        .order_by(Memory.created_at.desc())
    )
    return list(result.scalars().all())


async def delete_memory(session: AsyncSession, memory_id: uuid.UUID, user_id: uuid.UUID):
    result = await session.execute(
        select(Memory).where(Memory.id == memory_id, Memory.user_id == user_id, Memory.is_deleted == False)
    )
    memory = result.scalar_one_or_none()
    if not memory:
        raise NotFoundError("Memory not found")

    # Soft delete memory
    memory.is_deleted = True
    memory.embedding = None  # Clear embedding so it won't hit semantic search


async def search_user_memories(
    session: AsyncSession,
    user_id: uuid.UUID,
    query: str,
    limit: int = 5,
) -> list[Memory]:
    """Retrieve memories using Hybrid Search (pgvector semantic search + SQL keyword search)."""
    vector_results = []
    keyword_results = []

    # 1. Vector Search
    query_emb = None
    try:
        # Generate embedding for the search query
        query_emb = await generate_embedding(query, input_type="query")
    except Exception as e:
        logger.warning(f"Search query embedding failed: {e}")

    if query_emb:
        try:
            # cosine_distance: smaller is closer
            distance = Memory.embedding.cosine_distance(query_emb)
            result = await session.execute(
                select(Memory, distance.label("distance"))
                .where(
                    Memory.user_id == user_id,
                    Memory.is_deleted == False,
                    Memory.embedding.isnot(None),
                )
                .order_by(distance)
                .limit(limit)
            )
            rows = result.all()
            for row in rows:
                mem = row[0]
                dist = row[1]
                # Cosine similarity is 1.0 - cosine_distance
                # Convert to score (e.g. 0 to 1 range)
                mem.score = max(0.0, min(1.0, 1.0 - dist)) if dist is not None else 1.0
                vector_results.append(mem)
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            await session.rollback()

    # 2. Keyword Search
    pattern = f"%{query}%"
    try:
        result = await session.execute(
            select(Memory)
            .where(
                Memory.user_id == user_id,
                Memory.is_deleted == False,
                or_(Memory.title.ilike(pattern), Memory.raw_content.ilike(pattern)),
            )
            .order_by(Memory.created_at.desc())
            .limit(limit)
        )
        keyword_results = list(result.scalars().all())
    except Exception as e:
        logger.error(f"Keyword search failed: {e}")

    # 3. Merge & Rank (Hybrid Scoring: 0.7 * Vector Score + 0.3 * Keyword Score)
    merged: dict[uuid.UUID, Memory] = {}

    # Process vector results
    for mem in vector_results:
        mem.score = 0.7 * (mem.score or 0.0)
        merged[mem.id] = mem

    # Process keyword results
    for mem in keyword_results:
        if mem.id in merged:
            merged[mem.id].score = (merged[mem.id].score or 0.0) + 0.3
        else:
            mem.score = 0.3
            merged[mem.id] = mem

    # Sort merged results by score descending
    sorted_memories = sorted(merged.values(), key=lambda m: m.score or 0.0, reverse=True)

    return sorted_memories[:limit]
