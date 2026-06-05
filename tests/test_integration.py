import asyncio
import os
import uuid
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

# Configure settings env before imports
os.environ["DATABASE_URL"] = "postgresql+asyncpg://postgres:postgres@localhost:5432/koi"
os.environ["LOCAL_STORAGE_DIR"] = "./test_storage"

from app.database import Base, engine, async_session
from app.modules.user.models import User
from app.modules.auth.service import get_password_hash, verify_password
from app.modules.file.service import chunk_text
from app.modules.file.models import File, FileStatus
from app.modules.memory.models import Memory, MemoryContentType
from app.modules.memory.service import create_file_chunk_memory, create_user_memory, search_user_memories
from app.modules.ai.embedding import generate_embedding
from app.modules.ai.providers import generate_response
from app.modules.ai.context import retrieve_context
from app.modules.chat.models import Conversation, Message, MessageRole


@pytest.fixture(scope="session", autouse=True)
def setup_storage():
    os.makedirs("./test_storage", exist_ok=True)
    yield
    # Cleanup storage directory after tests
    import shutil
    if os.path.exists("./test_storage"):
        shutil.rmtree("./test_storage")


@pytest.mark.asyncio
async def test_koi_integration_flow():
    # 1. DB Setup: Initialize Schema
    async with engine.begin() as conn:
        from sqlalchemy import text
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

    async with async_session() as session:
        # 2. Test User Auto-Registration / Auth Flow
        test_email = "test@koi.com"
        test_password = "securepassword123"
        hashed = get_password_hash(test_password)
        
        user = User(email=test_email, hashed_password=hashed, full_name="Koi Test User")
        session.add(user)
        await session.commit()
        await session.refresh(user)

        assert user.email == test_email
        assert verify_password(test_password, user.hashed_password)

        # 3. Test File parsing metadata & chunking logic
        test_content = (
            "KOI is a lightweight clone of AIMA built to store knowledge and memory in a single table. "
            "It runs on FastAPI, PostgreSQL, and pgvector. Voyage AI is used for embeddings."
        )
        chunks = chunk_text(test_content, chunk_size=50, overlap=10)
        assert len(chunks) > 0

        # Simulate upload
        file_record = File(
            user_id=user.id,
            filename="document.txt",
            content_type="text/plain",
            size=len(test_content),
            storage_key="./test_storage/document.txt",
            status=FileStatus.ready,
            extracted_text=test_content
        )
        session.add(file_record)
        await session.commit()
        await session.refresh(file_record)

        # 4. Test Ingestion into Unified Memory table
        for idx, chunk in enumerate(chunks):
            await create_file_chunk_memory(
                session=session,
                user_id=user.id,
                filename=file_record.filename,
                chunk_index=idx + 1,
                chunk_text=chunk,
                file_id=file_record.id
            )
        await session.commit()

        # Check if chunks are saved in memories
        result = await session.execute(
            select(Memory).where(Memory.user_id == user.id, Memory.content_type == MemoryContentType.file)
        )
        memories = result.scalars().all()
        assert len(memories) == len(chunks)
        assert memories[0].source_file_id == file_record.id

        # 5. Test Unified Search (Keyword fallbacks)
        search_results = await search_user_memories(session, user.id, "pgvector")
        assert len(search_results) > 0
        assert "pgvector" in search_results[0].raw_content.lower() or "pgvector" in search_results[0].title.lower()

        # 6. Test RAG Context Assembly and Chat history
        conv = Conversation(user_id=user.id, title="Test Chat", model="gemini-2.5-flash")
        session.add(conv)
        await session.commit()
        await session.refresh(conv)

        # Append messages
        msg_user = Message(conversation_id=conv.id, role=MessageRole.user, content="What is KOI?")
        session.add(msg_user)
        await session.commit()

        # Retrieve RAG context
        rag_messages = await retrieve_context(session, user.id, conv.id, "What is KOI?")
        assert len(rag_messages) > 1  # includes system prompt with context and history
        assert "--- CONTEXT ---" in rag_messages[0]["content"]
        assert "KOI is a lightweight clone" in rag_messages[0]["content"]
