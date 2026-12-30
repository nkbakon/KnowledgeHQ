from pydantic import (
    BaseModel,
    Field,
    field_validator
)

from app.core.config import settings


class SemanticSearchRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000
    )

    top_k: int = Field(
        default=settings.search_default_top_k,
        ge=1,
        le=settings.search_max_top_k
    )

    min_similarity: float = Field(
        default=settings.search_default_min_similarity,
        ge=-1.0,
        le=1.0
    )

    document_ids: list[int] | None = Field(
        default=None,
        min_length=1,
        max_length=100
    )

    exact_search: bool = False

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError(
                "Search query cannot be empty"
            )

        return value

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(
        cls,
        value: list[int] | None
    ) -> list[int] | None:

        if value is None:
            return None

        if any(document_id <= 0 for document_id in value):

            raise ValueError(
                "Document IDs must be positive"
            )

        return list(dict.fromkeys(value))


class SearchResult(BaseModel):

    rank: int

    chunk_id: int

    document_id: int

    document_title: str

    document_page_id: int

    page_number: int | None

    section_number: int

    chunk_index: int

    content: str

    character_count: int

    similarity: float

    cosine_distance: float


class SemanticSearchResponse(BaseModel):

    query: str

    embedding_model: str

    embedding_dimensions: int

    top_k: int

    min_similarity: float

    exact_search: bool

    total_results: int

    embedding_time_ms: float

    retrieval_time_ms: float

    total_time_ms: float

    results: list[SearchResult]


class SearchStatsResponse(BaseModel):

    total_documents: int

    indexed_documents: int

    total_chunks: int

    searchable_chunks: int

    embedding_model: str

    embedding_dimensions: int

    vector_extension_version: str | None

    hnsw_index_exists: bool

    hnsw_index_size_bytes: int | None
