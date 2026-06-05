"""Database seeding script for KOI.

Creates a default test user and populated sample memories.
"""
import asyncio
import logging
import sys

from sqlalchemy import select
from app.database import async_session, Base, engine
# Import all models to populate SQLAlchemy metadata
import app.modules.user.models  # noqa: F401
import app.modules.file.models  # noqa: F401
import app.modules.memory.models  # noqa: F401
import app.modules.chat.models  # noqa: F401

from app.modules.user.models import User
from app.modules.auth.service import get_password_hash
from app.modules.memory.models import Memory, MemoryContentType
from app.modules.ai.embedding import generate_embedding
from app.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("seed")

SAMPLE_MEMORIES = [
    {
        "title": "Giới thiệu về KOI",
        "raw_content": "KOI là một trợ lý AI thông minh cá nhân (Second Brain) được thiết kế tối giản, hỗ trợ lưu trữ ghi chú, chunks từ file tài liệu và tìm kiếm ngữ cảnh thông qua vector database.",
        "categories": ["system", "intro"]
    },
    {
        "title": "Công thức nấu Phở Bò truyền thống",
        "raw_content": "Để làm nước dùng Phở Bò ngon cần hầm xương ống bò trong 6-8 tiếng cùng với hành tây nướng, gừng nướng, thảo quả, hoa hồi, quế chi, tiểu hồi và đinh hương.",
        "categories": ["recipe", "food"]
    },
    {
        "title": "Thông tin dự án Phoenix",
        "raw_content": "Dự án Phoenix sẽ chính thức golive vào ngày 15/07/2026. Đội ngũ phát triển gồm 5 người: Nam (Leader), Bình (Backend), An (Frontend), Linh (Tester) và Vy (UI/UX).",
        "categories": ["work", "project"]
    }
]


async def seed_data():
    logger.info("Starting database seeding...")
    
    # Ensure tables are created
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        
    async with async_session() as session:
        # 1. Create default seed user
        email = "seed_user@example.com"
        result = await session.execute(select(User).where(User.email == email))
        user = result.scalar_one_or_none()
        
        if not user:
            logger.info(f"Creating default user: {email}")
            user = User(
                email=email,
                hashed_password=get_password_hash("password123"),
                full_name="Koi Seed User",
                is_active=True
            )
            session.add(user)
            await session.flush()  # get user.id
        else:
            logger.info(f"User {email} already exists.")
            
        # 2. Check if we already seeded memories
        result = await session.execute(
            select(Memory).where(Memory.user_id == user.id)
        )
        existing_memories = result.scalars().all()
        if existing_memories:
            logger.info("Database already contains memories for this user. Skipping memory seeding.")
            await session.commit()
            return
            
        # 3. Insert sample memories with embeddings
        for sample in SAMPLE_MEMORIES:
            logger.info(f"Generating embedding for memory: '{sample['title']}'")
            try:
                # If Voyage API Key is present, it will generate a real 1024-dim embedding
                embedding = await generate_embedding(sample["raw_content"])
            except Exception as e:
                logger.warning(f"Failed to generate embedding using Voyage AI: {e}. Using a zero-filled fallback vector.")
                embedding = [0.0] * 1024
                
            memory = Memory(
                user_id=user.id,
                title=sample["title"],
                raw_content=sample["raw_content"],
                content_type=MemoryContentType.note,
                categories=sample["categories"],
                embedding=embedding
            )
            session.add(memory)
            
        await session.commit()
        logger.info("Database seeding completed successfully!")
        logger.info(f"Credentials:\n  Email: {email}\n  Password: password123")


if __name__ == "__main__":
    asyncio.run(seed_data())
