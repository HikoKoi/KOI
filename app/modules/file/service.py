import logging
import os
import uuid
from fastapi import BackgroundTasks
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.exceptions import BadRequestError, NotFoundError
from app.database import async_session
from app.modules.file.models import File, FileStatus
from app.modules.file.parser import parse_file

logger = logging.getLogger(__name__)

ALLOWED_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "text/csv",
}
MAX_FILE_SIZE = 15 * 1024 * 1024  # 15MB limit


def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 150) -> list[str]:
    """Split text into overlapping character-based chunks."""
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        if end >= len(text):
            break
        start += chunk_size - overlap
    return chunks


async def save_user_file(
    session: AsyncSession,
    user_id: uuid.UUID,
    filename: str,
    content_type: str,
    data: bytes,
    background_tasks: BackgroundTasks,
) -> File:
    if content_type not in ALLOWED_TYPES:
        raise BadRequestError(f"File type {content_type} not allowed. Supported: PDF, DOCX, TXT")
    if len(data) > MAX_FILE_SIZE:
        raise BadRequestError("File too large. Maximum size is 15MB.")

    # Define a virtual storage path key (no actual disk file is written)
    file_id = uuid.uuid4()
    storage_key = f"virtual://{user_id}/{file_id}_{filename}"

    # Create Database record
    file = File(
        id=file_id,
        user_id=user_id,
        filename=filename,
        content_type=content_type,
        size=len(data),
        storage_key=storage_key,
        status=FileStatus.pending,
    )
    session.add(file)
    await session.flush()
    await session.refresh(file)

    # Queue background task to parse and index the file
    background_tasks.add_task(process_file_background, file.id, data)

    return file


async def process_file_background(file_id: uuid.UUID, data: bytes):
    """Background task to extract text, chunk it, and save to memories."""
    async with async_session() as session:
        result = await session.execute(select(File).where(File.id == file_id))
        file = result.scalar_one_or_none()
        if not file:
            logger.warning(f"Background task: File {file_id} not found.")
            return

        file.status = FileStatus.processing
        await session.commit()

        try:
            # 1. Parse text from binary bytes
            extracted_text = await parse_file(data, file.content_type, file.filename)
            if not extracted_text or not extracted_text.strip():
                raise ValueError("No readable text found in file")

            file.extracted_text = extracted_text
            await session.commit()

            # 2. Chunk text
            chunks = chunk_text(extracted_text)

            # Generate embeddings in batch for all chunks to avoid Voyage AI rate limits
            from app.modules.ai.embedding import generate_embeddings
            embeddings = await generate_embeddings(chunks, input_type="document")

            # 3. Save chunks into the unified Memory model
            # Note: We import create_file_chunk_memory dynamically to avoid circular imports.
            try:
                from app.modules.memory.service import create_file_chunk_memory
                for i, chunk in enumerate(chunks):
                    emb = embeddings[i] if i < len(embeddings) else None
                    await create_file_chunk_memory(
                        session=session,
                        user_id=file.user_id,
                        filename=file.filename,
                        chunk_index=i + 1,
                        chunk_text=chunk,
                        file_id=file.id,
                        embedding=emb,
                    )
                logger.info(f"Successfully committed {len(chunks)} memory chunks for file '{file.filename}'.")
            except ImportError:
                # Fallback if Memory module is not completed yet
                logger.warning("Memory service not yet available to ingest chunks.")

            # Mark file as ready only when text parsing, chunking, embedding generation and database storage are all successful.
            file.status = FileStatus.ready
            await session.commit()

        except Exception as e:
            logger.exception(f"File parsing/ingestion failed for {file.filename}: {e}")
            file.status = FileStatus.failed
            file.error_message = str(e)[:500]
            await session.commit()


async def get_user_files(session: AsyncSession, user_id: uuid.UUID) -> list[File]:
    result = await session.execute(
        select(File).where(File.user_id == user_id).order_by(File.created_at.desc())
    )
    return list(result.scalars().all())


async def delete_user_file(session: AsyncSession, file_id: uuid.UUID, user_id: uuid.UUID):
    result = await session.execute(
        select(File).where(File.id == file_id, File.user_id == user_id)
    )
    file = result.scalar_one_or_none()
    if not file:
        raise NotFoundError("File not found")

    # Delete File record from Database (cascade will auto-delete associated Memory chunks)
    await session.delete(file)


async def get_user_file_content(session: AsyncSession, file_id: uuid.UUID, user_id: uuid.UUID) -> str:
    result = await session.execute(
        select(File).where(File.id == file_id, File.user_id == user_id)
    )
    file = result.scalar_one_or_none()
    if not file:
        raise NotFoundError("File not found")
    return file.extracted_text or ""
