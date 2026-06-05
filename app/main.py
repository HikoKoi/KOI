from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.config import settings
from app.core.exceptions import register_exception_handlers
from app.database import Base, engine


# Import all models first to populate metadata before table creation
import app.modules.user.models  # noqa: F401
import app.modules.file.models  # noqa: F401
import app.modules.memory.models  # noqa: F401
import app.modules.chat.models  # noqa: F401

from app.modules.auth.router import router as auth_router
from app.modules.file.router import router as file_router
from app.modules.memory.router import router as memory_router
from app.modules.chat.router import router as chat_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Ensure pgvector extension and create all tables
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.run_sync(Base.metadata.create_all)
    yield
    # Shutdown
    await engine.dispose()


app = FastAPI(
    title="KOI API",
    description="KOI - AI Memory Assistant Clone",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)

app.include_router(auth_router, prefix="/api/v1/auth", tags=["auth"])
app.include_router(file_router, prefix="/api/v1/files", tags=["files"])
app.include_router(memory_router, prefix="/api/v1/memories", tags=["memories"])
app.include_router(chat_router, prefix="/api/v1/chat", tags=["chat"])


@app.get("/health", tags=["health"])
async def health_check():
    from app.core.schemas import success
    return success(data={"status": "ok", "app": settings.APP_NAME, "env": settings.APP_ENV})
