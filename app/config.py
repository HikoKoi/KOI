import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "KOI"
    APP_ENV: str = "development"
    SECRET_KEY: str = "supersecretkeyforjwtverificationchangeinproduction"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440 #1440 -> 24 hours

    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/koi"
    LOCAL_STORAGE_DIR: str = "./storage"

    GEMINI_API_KEY: str = ""
    VOYAGE_API_KEY: str = ""
    VOYAGE_EMBEDDING_MODEL: str = "voyage-3"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

# Ensure local storage directory exists
os.makedirs(settings.LOCAL_STORAGE_DIR, exist_ok=True)
