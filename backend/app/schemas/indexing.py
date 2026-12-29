from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class IndexStatusResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    document_id: int

    indexing_status: Literal[
        "not_indexed",
        "indexing",
        "indexed",
        "failed"
    ]

    chunk_count: int
    indexed_at: datetime | None
    indexing_error: str | None


class IndexResponse(BaseModel):

    document_id: int
    indexing_status: str
    chunk_count: int
    embedding_model: str
    embedding_dimensions: int
    indexed_at: datetime


class ChunkResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int
    document_id: int
    document_page_id: int
    chunk_index: int
    page_number: int | None
    section_number: int
    content: str
    character_count: int
    embedding_model: str
    embedding_dimensions: int
    chunk_size: int
    chunk_overlap: int
    created_at: datetime


class ChunkListResponse(BaseModel):

    document_id: int
    total: int
    offset: int
    limit: int
    items: list[ChunkResponse]
