from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API Configuration
    PROJECT_NAME: str = "Vortex AI API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    ALLOWED_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
    ]

    # Database (PostgreSQL / Neon)
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/vortex",
        description="Async PostgreSQL connection URI"
    )

    # Redis (Broker & Streams)
    REDIS_URL: str = Field(default="redis://localhost:6379/0")
    CELERY_BROKER_URL: str = Field(default="redis://localhost:6379/0")
    CELERY_RESULT_BACKEND: str = Field(default="redis://localhost:6379/1")

    # Qdrant Vector Store
    QDRANT_URL: str = Field(default="http://localhost:6333")
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "vortex_documents"
    VECTOR_DIMENSION: int = 768

    # Google Gemini AI
    GEMINI_API_KEY: str = Field(default="")
    GEMINI_EMBEDDING_MODEL: str = "models/text-embedding-004"
    GEMINI_LLM_MODEL: str = "gemini-2.5-flash"

    # AWS S3 Object Storage
    AWS_ACCESS_KEY_ID: str = Field(default="")
    AWS_SECRET_ACCESS_KEY: str = Field(default="")
    AWS_REGION: str = "us-east-1"
    S3_BUCKET_NAME: str = "vortex-uploads"
    S3_PRESIGNED_EXPIRATION_SECONDS: int = 300  # 5 minutes
    MAX_FILE_SIZE_BYTES: int = 52_428_800  # 50 MB
    DEFAULT_STORAGE_QUOTA_BYTES: int = 524_288_000  # 500 MB

    # Grobid Server for Research Papers
    GROBID_URL: str = "http://localhost:8070"

    # Auth & Security
    NEXTAUTH_SECRET: str = Field(default="vortex-development-secret-key-change-in-production-32bytes")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days

    @field_validator("NEXTAUTH_SECRET")
    @classmethod
    def validate_jwt_secret(cls, v: str, info) -> str:
        env = info.data.get("ENVIRONMENT", "development")
        if env == "production":
            if not v or "development-secret-key" in v or len(v) < 32:
                raise ValueError(
                    "CRITICAL SECURITY CONFIGURATION ERROR: NEXTAUTH_SECRET must be explicitly configured with "
                    "at least 32 characters in production environments."
                )
        return v


settings = Settings()
