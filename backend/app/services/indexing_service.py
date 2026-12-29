import hashlib
import json
import logging

from datetime import datetime, timezone

from sqlalchemy import select, delete, func
from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.document import Document
from app.models.document_page import DocumentPage
from app.models.document_chunk import DocumentChunk

from app.schemas.indexing import (
    IndexResponse,
    IndexStatusResponse,
    ChunkResponse,
    ChunkListResponse
)

from app.services.chunking_service import (
    ChunkingService,
    ChunkData
)

from app.services.embedding_service import (
    EmbeddingService,
    EmbeddingServiceError
)


logger = logging.getLogger(__name__)


class IndexingServiceError(Exception):
    pass


class IndexDocumentNotFoundError(
    IndexingServiceError
):
    pass


class IndexDocumentNotReadyError(
    IndexingServiceError
):
    pass


class IndexInProgressError(
    IndexingServiceError
):
    pass


class IndexContentChangedError(
    IndexingServiceError
):
    pass


class IndexLimitError(
    IndexingServiceError
):
    pass


def _get_document(
    db: Session,
    document_id: int,
    lock: bool = False
) -> Document:

    statement = select(Document).where(
        Document.id == document_id
    )

    if lock:
        statement = statement.with_for_update()

    document = db.scalar(statement)

    if document is None:
        raise IndexDocumentNotFoundError(
            "Document not found"
        )

    return document


def _get_pages(
    db: Session,
    document_id: int
) -> list[DocumentPage]:

    return list(
        db.scalars(
            select(DocumentPage)
            .where(
                DocumentPage.document_id == document_id
            )
            .order_by(
                DocumentPage.section_number,
                DocumentPage.id
            )
        ).all()
    )


def _content_fingerprint(
    pages: list[DocumentPage]
) -> str:

    payload = [
        {
            "id": page.id,
            "page_number": page.page_number,
            "section_number": page.section_number,
            "content": page.content
        }
        for page in pages
    ]

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def index_document(
    db: Session,
    document_id: int
) -> IndexResponse:

    claimed = False

    try:

        # Phase 1: claim the indexing operation.

        document = _get_document(
            db,
            document_id,
            lock=True
        )

        if document.status != "completed":
            raise IndexDocumentNotReadyError(
                "Document processing must be completed first"
            )

        if document.indexing_status == "indexing":
            raise IndexInProgressError(
                "Document indexing is already in progress"
            )

        document.indexing_status = "indexing"
        document.indexing_error = None

        db.commit()

        claimed = True

        # Phase 2: read and chunk extracted content.

        pages = _get_pages(
            db,
            document_id
        )

        if not pages:
            raise IndexDocumentNotReadyError(
                "No extracted document content is available"
            )

        original_fingerprint = _content_fingerprint(
            pages
        )

        chunking_service = ChunkingService()

        all_chunks: list[ChunkData] = []

        for page in pages:

            chunks = chunking_service.split_page(
                document_id=document_id,
                document_page_id=page.id,
                page_number=page.page_number,
                section_number=page.section_number,
                content=page.content
            )

            all_chunks.extend(chunks)

            if (
                len(all_chunks)
                > settings.max_chunks_per_document
            ):
                raise IndexLimitError(
                    "Document exceeds the maximum chunk limit"
                )

        if not all_chunks:
            raise IndexDocumentNotReadyError(
                "No non-empty chunks could be generated"
            )

        # Release the read transaction before calling Gemini.

        db.rollback()

        # Phase 3: generate embeddings.

        embedding_service = EmbeddingService()

        try:

            embeddings = (
                embedding_service.embed_documents(
                    [
                        chunk.content
                        for chunk in all_chunks
                    ]
                )
            )

        finally:
            embedding_service.close()

        if len(embeddings) != len(all_chunks):
            raise IndexingServiceError(
                "Chunk and embedding counts do not match"
            )

        # Phase 4: validate and persist the new index.

        document = _get_document(
            db,
            document_id,
            lock=True
        )

        if (
            document.status != "completed"
            or document.indexing_status != "indexing"
        ):
            raise IndexContentChangedError(
                "Document state changed during indexing"
            )

        current_pages = _get_pages(
            db,
            document_id
        )

        if (
            _content_fingerprint(current_pages)
            != original_fingerprint
        ):
            raise IndexContentChangedError(
                "Document content changed during indexing"
            )

        # Remove the previous index only after the
        # replacement embeddings have been generated.

        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document_id
            )
        )

        for chunk, embedding in zip(
            all_chunks,
            embeddings
        ):

            record = DocumentChunk(
                document_id=chunk.document_id,
                document_page_id=chunk.document_page_id,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                section_number=chunk.section_number,
                content=chunk.content,
                character_count=chunk.character_count,
                embedding=embedding,
                embedding_model=(
                    settings.gemini_embedding_model
                ),
                embedding_dimensions=(
                    settings.gemini_embedding_dimensions
                ),
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap
            )

            db.add(record)

        indexed_at = datetime.now(timezone.utc)

        document.indexing_status = "indexed"
        document.chunk_count = len(all_chunks)
        document.indexed_at = indexed_at
        document.indexing_error = None

        db.commit()

        return IndexResponse(
            document_id=document_id,
            indexing_status="indexed",
            chunk_count=len(all_chunks),
            embedding_model=(
                settings.gemini_embedding_model
            ),
            embedding_dimensions=(
                settings.gemini_embedding_dimensions
            ),
            indexed_at=indexed_at
        )

    except Exception as exc:

        db.rollback()

        if claimed:

            try:

                document = db.scalar(
                    select(Document)
                    .where(Document.id == document_id)
                    .with_for_update()
                )

                if (
                    document is not None
                    and document.indexing_status == "indexing"
                ):

                    document.indexing_status = "failed"

                    if isinstance(
                        exc,
                        (
                            IndexingServiceError,
                            EmbeddingServiceError
                        )
                    ):
                        document.indexing_error = str(exc)

                    else:
                        document.indexing_error = (
                            "Unexpected indexing failure"
                        )

                    db.commit()

            except Exception:

                db.rollback()

                logger.exception(
                    "Unable to update indexing failure status"
                )

        if isinstance(
            exc,
            (
                IndexingServiceError,
                EmbeddingServiceError
            )
        ):
            raise

        logger.error(
            "Document indexing failed: %s",
            type(exc).__name__
        )

        raise IndexingServiceError(
            "Document indexing failed"
        ) from exc


def get_index_status(
    db: Session,
    document_id: int
) -> IndexStatusResponse:

    document = _get_document(
        db,
        document_id
    )

    return IndexStatusResponse(
        document_id=document.id,
        indexing_status=document.indexing_status,
        chunk_count=document.chunk_count,
        indexed_at=document.indexed_at,
        indexing_error=document.indexing_error
    )


def get_document_chunks(
    db: Session,
    document_id: int,
    offset: int = 0,
    limit: int = 20
) -> ChunkListResponse:

    _get_document(
        db,
        document_id
    )

    total = db.scalar(
        select(func.count(DocumentChunk.id))
        .where(
            DocumentChunk.document_id == document_id
        )
    ) or 0

    chunks = db.scalars(
        select(DocumentChunk)
        .where(
            DocumentChunk.document_id == document_id
        )
        .order_by(
            DocumentChunk.section_number,
            DocumentChunk.document_page_id,
            DocumentChunk.chunk_index
        )
        .offset(offset)
        .limit(limit)
    ).all()

    return ChunkListResponse(
        document_id=document_id,
        total=total,
        offset=offset,
        limit=limit,
        items=[
            ChunkResponse.model_validate(chunk)
            for chunk in chunks
        ]
    )
