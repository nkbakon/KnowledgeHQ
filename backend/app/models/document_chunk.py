
from datetime import datetime

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func
)

from pgvector.sqlalchemy import Vector

from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base
from sqlalchemy import Index


class DocumentChunk(Base):

    __tablename__ = "document_chunks"

    __table_args__ = (

        UniqueConstraint(
            "document_page_id",
            "chunk_index",
            name="uq_document_page_chunk"
        ),

        Index(
            "ix_document_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={
                "embedding": "vector_cosine_ops"
            },
            postgresql_with={
                "m": 16,
                "ef_construction": 64
            }
        ),

    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    document_id: Mapped[int] = mapped_column(
        ForeignKey(
            "documents.id",
            ondelete="CASCADE"
        ),
        nullable=False,
        index=True
    )

    document_page_id: Mapped[int] = mapped_column(
        ForeignKey(
            "document_pages.id",
            ondelete="CASCADE"
        ),
        nullable=False,
        index=True
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    page_number: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    section_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    character_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    embedding: Mapped[list[float]] = mapped_column(
        Vector(768),
        nullable=False
    )

    embedding_model: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    embedding_dimensions: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    chunk_size: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    chunk_overlap: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )
