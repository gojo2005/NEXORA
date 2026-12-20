
"""
Centralized configuration for the NEXORA application.

Loads environment variables from the .env.nexora file,
validates their values, and provides a shared
configuration object to all application modules.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Absolute path of the NEXORA project root
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application-wide configuration settings."""

    # ==============================
    # Application Configuration
    # ==============================

    APP_NAME: str = "NEXORA"
    APP_VERSION: str = "1.0.0"
    APP_ENV: Literal["development", "testing", "production"] = "development"

    # ==============================
    # LLM Configuration
    # ==============================

    GROQ_API_KEY: SecretStr = SecretStr("")
    GOOGLE_API_KEY: SecretStr = SecretStr("")

    GROQ_MODEL: str = "openai/gpt-oss-120b"
    VISION_PROVIDER: Literal["groq", "gemini"] = "groq"
    GROQ_VISION_MODEL: str = "qwen/qwen3.8-27b"
    OPENROUTER_API_KEY: SecretStr = SecretStr("")
    OPENROUTER_VISION_MODEL: str = "openrouter/free"
    VISION_OPENROUTER_FALLBACK: bool = True
    VISION_GEMINI_FALLBACK: bool = False
    VISION_MAX_RETRIES: int = Field(default=2, ge=0, le=3)
    VISION_MIN_INTERVAL: float = Field(default=2, ge=0, le=30)
    VISION_MAX_WAIT: float = Field(default=10, gt=0, le=60)
    VISION_MAX_OUTPUT_TOKENS: int = Field(default=768, gt=0)
    GEMINI_MODEL: str = "gemini-3.8-flash"

    LLM_TEMPERATURE: float = Field(default=0.1, ge=0, le=2)
    LLM_MAX_TOKENS: int = Field(default=4096, gt=0)

    # ==============================
    # Research Configuration
    # ==============================

    MAX_RESEARCH_TASKS: int = Field(default=6, ge=1, le=6)
    MAX_SEARCH_RESULTS: int = Field(default=5, gt=0)
    MAX_CONCURRENT_AGENTS: int = Field(default=2, ge=1, le=6)
    REQUEST_TIMEOUT: int = Field(default=25, ge=1, le=60)

    # ==============================
    # Embedding Configuration
    # ==============================

    EMBEDDING_MODEL: Literal["llama-text-embed-v2"] = "llama-text-embed-v2"
    RERANK_PROVIDER: Literal["pinecone", "disabled"] = "pinecone"
    PINECONE_API_KEY: SecretStr = SecretStr("")
    PINECONE_INDEX: str = Field("nexora-docs-v1", pattern=r"^nexora-[a-z0-9-]{1,37}[a-z0-9]$")

    # ==============================
    # Retrieval Configuration
    # ==============================

    CHUNK_SIZE: int = Field(default=1000, gt=0)
    CHUNK_OVERLAP: int = Field(default=200, ge=0)

    DENSE_TOP_K: int = Field(default=20, gt=0)
    SPARSE_TOP_K: int = Field(default=20, gt=0)
    RERANK_TOP_K: int = Field(default=5, gt=0)

    RRF_K: int = Field(default=60, gt=0)

    # ==============================
    # SQLite Configuration
    # ==============================

    DATABASE_PATH: Path = Path("data/database/nexora.db")
    CHECKPOINT_DB_PATH: Path = Path(
        "data/database/checkpoints.db"
    )

    # ==============================
    # Redis Configuration
    # ==============================

    REDIS_ENABLED: bool = False
    REDIS_URL: SecretStr = SecretStr("")
    CACHE_TTL: int = Field(default=3600, gt=0)
    CACHE_MAX_ENTRIES: int = Field(default=500, gt=0)
    PARTIAL_CACHE_TTL: int = Field(default=300, gt=0)

    # ==============================
    # File Storage
    # ==============================

    DOCUMENTS_DIR: Path = Path("data/documents")
    IMAGES_DIR: Path = Path("data/images")
    TABLES_DIR: Path = Path("data/tables")
    REPORTS_DIR: Path = Path("data/reports")

    MAX_UPLOAD_SIZE_MB: int = Field(default=10, ge=1, le=20)
    MAX_PDF_PAGES: int = Field(default=30, ge=1, le=60)
    MAX_VISION_CALLS: int = Field(default=10, ge=0, le=30)
    MAX_INGESTION_VISION_CALLS: int = Field(default=5, ge=0, le=30)
    SESSION_TTL_HOURS: int = Field(default=24, ge=1, le=168)
    MAX_SESSIONS_PER_HOUR: int = Field(default=60, ge=1)
    MAX_SESSIONS_PER_DAY: int = Field(default=300, ge=1)
    MAX_QUICK_PER_HOUR: int = Field(default=5, ge=1)
    MAX_DEEP_PER_HOUR: int = Field(default=2, ge=1)
    MAX_UPLOADS_PER_HOUR: int = Field(default=2, ge=1)
    MAX_RETRIEVALS_PER_HOUR: int = Field(default=10, ge=1)
    MAX_RESEARCH_PER_DAY: int = Field(default=30, ge=1)
    MAX_UPLOADS_PER_DAY: int = Field(default=10, ge=1)
    MAX_RETRIEVALS_PER_DAY: int = Field(default=60, ge=1)
    SHARED_PEER_MULTIPLIER: int = Field(default=3, ge=1)
    MAX_CONCURRENT_RESEARCH: int = Field(default=2, ge=1, le=4)

    # ==============================
    # Logging
    # ==============================

    LOG_LEVEL: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"

    # Tell Pydantic how to load environment variables
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env.nexora",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore", hide_input_in_errors=True
    )

    @model_validator(mode="after")
    def validate_configuration(self):
        """Validate relationships between settings."""

        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
            )

        if self.RERANK_TOP_K > (
            self.DENSE_TOP_K + self.SPARSE_TOP_K
        ):
            raise ValueError(
                "RERANK_TOP_K exceeds the maximum candidate count."
            )

        if self.REDIS_ENABLED and not self.REDIS_URL.get_secret_value().startswith("rediss://"):
            raise ValueError("Use a TLS rediss:// URL when Redis is enabled.")
        # Convert relative paths into absolute paths
        path_fields = (
            "DATABASE_PATH",
            "CHECKPOINT_DB_PATH",
            "DOCUMENTS_DIR",
            "IMAGES_DIR",
            "TABLES_DIR",
            "REPORTS_DIR",
        )

        for field_name in path_fields:
            path = getattr(self, field_name)

            if not path.is_absolute():
                setattr(
                    self,
                    field_name,
                    BASE_DIR / path
                )

        return self

    @property
    def rerank_configured(self) -> bool:
        return self.RERANK_PROVIDER == "pinecone" and bool(self.PINECONE_API_KEY)

    def create_directories(self) -> None:
        """Create directories required by the application."""

        directories = [
            self.DATABASE_PATH.parent,
            self.CHECKPOINT_DB_PATH.parent,
            self.DOCUMENTS_DIR,
            self.IMAGES_DIR,
            self.TABLES_DIR,
            self.REPORTS_DIR,
        ]

        for directory in directories:
            directory.mkdir(
                parents=True,
                exist_ok=True
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Create and cache the application settings."""

    return Settings()


# Shared configuration instance
settings = get_settings()
