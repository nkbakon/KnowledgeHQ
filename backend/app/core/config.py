from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal, Annotated
from pydantic import BeforeValidator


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

    gemini_embedding_dimensions: Annotated[
        Literal[768],
        BeforeValidator(int)
    ] = 768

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

    # Semantic search settings

    search_default_top_k: int = Field(
        default=5,
        ge=1,
        le=100
    )

    search_max_top_k: int = Field(
        default=20,
        ge=1,
        le=100
    )

    search_default_min_similarity: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0
    )

    hnsw_ef_search: int = Field(
        default=100,
        ge=1,
        le=1000
    )

    @model_validator(mode="after")
    def validate_search_settings(self):

        if self.search_default_top_k > self.search_max_top_k:

            raise ValueError(
                "Default Top-K cannot exceed maximum Top-K"
            )

        if self.hnsw_ef_search < self.search_max_top_k:

            raise ValueError(
                "HNSW ef_search must be at least maximum Top-K"
            )

        return self

    # RAG settings

    rag_top_k: int = Field(
        default=10,
        ge=1,
        le=100
    )

    rag_max_context_chunks: int = Field(
        default=6,
        ge=1,
        le=20
    )

    rag_min_similarity: float = Field(
        default=0.35,
        ge=-1.0,
        le=1.0
    )

    rag_max_input_tokens: int = Field(
        default=6000,
        ge=1000
    )

    rag_max_output_tokens: int = Field(
        default=2048,
        ge=256
    )

    rag_token_safety_margin: int = Field(
        default=512,
        ge=0
    )

    rag_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0
    )

    @model_validator(mode="after")
    def validate_rag_settings(self):

        if self.rag_top_k > self.search_max_top_k:

            raise ValueError(
                "RAG Top-K cannot exceed search maximum Top-K"
            )

        if self.rag_max_context_chunks > self.rag_top_k:

            raise ValueError(
                "Maximum context chunks cannot exceed RAG Top-K"
            )

        if (
            self.rag_max_input_tokens
            - self.rag_token_safety_margin
            < 500
        ):

            raise ValueError(
                "RAG input token budget is too small"
            )

        return self


settings = Settings()
