from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    app_name: str = "KnowledgeHQ"
    app_version: str = "1.0.0"
    database_url: str

    # Document storage settings

    upload_dir: Path = Path("uploads")

    max_upload_size_mb: int = Field(
        default=20,
        gt=0
    )

    max_pdf_pages: int = Field(
        default=500,
        gt=0
    )

    max_extracted_characters: int = Field(
        default=2_000_000,
        gt=0
    )

    # Gemini settings

    gemini_api_key: SecretStr = SecretStr("")

    gemini_model: str = "gemini-2.5-flash"

    gemini_temperature: float = Field(
        default=0.2,
        ge=0,
        le=2
    )

    gemini_max_output_tokens: int = Field(
        default=4096,
        gt=0
    )

    gemini_max_input_tokens: int = Field(
        default=16000,
        gt=0
    )

    ai_max_context_characters: int = Field(
        default=30000,
        gt=0
    )

    @property
    def upload_path(self) -> Path:
        return (BASE_DIR / self.upload_dir).resolve()

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Document chunking settings

    chunk_size: int = Field(
        default=1000,
        gt=0
    )

    chunk_overlap: int = Field(
        default=150,
        ge=0
    )

    max_chunks_per_document: int = Field(
        default=2000,
        gt=0
    )

    # Embedding settings

    gemini_embedding_model: str = "gemini-embedding-001"

    gemini_embedding_dimensions: int = Field(
        default=768,
        gt=0
    )

    gemini_embedding_batch_size: int = Field(
        default=16,
        ge=1,
        le=100
    )

    @model_validator(mode="after")
    def validate_chunk_settings(self):

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size"
            )

        return self


settings = Settings()
