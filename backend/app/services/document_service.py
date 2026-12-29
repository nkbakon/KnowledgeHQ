import logging
from datetime import datetime, timezone

from fastapi import UploadFile
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_page import DocumentPage
from app.models.document_chunk import DocumentChunk

from app.schemas.document import DocumentCreate

from app.services.storage_service import (
    save_uploaded_file,
    delete_stored_file,
    resolve_storage_path
)

from app.services.extraction_service import (
    extract_document,
    ExtractionError
)


logger = logging.getLogger(__name__)


class DocumentConflictError(Exception):
    pass


def create_document(
    db: Session,
    data: DocumentCreate,
    file: UploadFile
) -> Document:

    stored_file = save_uploaded_file(file)

    document = Document(
        title=data.title,
        description=data.description,
        file_name=stored_file.original_name,
        file_type=stored_file.file_type,
        file_size=stored_file.file_size,
        storage_path=stored_file.storage_path,
        status="pending"
    )

    try:
        db.add(document)
        db.flush()
        db.commit()

    except Exception:
        db.rollback()

        try:
            delete_stored_file(stored_file.storage_path)
        except Exception:
            logger.exception("Upload cleanup failed")

        raise

    db.refresh(document)

    return document


def get_documents(
    db: Session,
    skip: int = 0,
    limit: int = 20
) -> list[Document]:

    statement = (
        select(Document)
        .order_by(Document.id.desc())
        .offset(skip)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


def get_document(
    db: Session,
    document_id: int
) -> Document | None:

    return db.get(Document, document_id)


def get_document_pages(
    db: Session,
    document_id: int,
    skip: int = 0,
    limit: int = 20
) -> list[DocumentPage]:

    statement = (
        select(DocumentPage)
        .where(
            DocumentPage.document_id == document_id
        )
        .order_by(DocumentPage.section_number)
        .offset(skip)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


def process_document(
    db: Session,
    document: Document
) -> Document:

    document_id = document.id

    # Lock document before starting processing.
    locked_document = db.scalar(
        select(Document)
        .where(Document.id == document_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )

    if locked_document is None:
        db.rollback()
        raise DocumentConflictError(
            "Document is no longer available"
        )

    # Prevent processing while indexing is active.
    if locked_document.indexing_status == "indexing":
        db.rollback()
        raise DocumentConflictError(
            "Document indexing is in progress"
        )

    # Prevent duplicate processing.
    if locked_document.status == "processing":
        db.rollback()
        raise DocumentConflictError(
            "Document is already being processed"
        )

    if not locked_document.storage_path:
        db.rollback()
        raise DocumentConflictError(
            "This document has no uploaded file"
        )

    storage_path = locked_document.storage_path
    file_type = locked_document.file_type

    # Mark document as processing before releasing initial lock.
    locked_document.status = "processing"
    locked_document.error_message = None
    locked_document.processed_at = None

    db.commit()

    # Perform extraction outside the database transaction.
    try:
        path = resolve_storage_path(storage_path)

        if not path.is_file():
            raise ExtractionError(
                "Uploaded file could not be found"
            )

        result = extract_document(
            path,
            file_type
        )

    except Exception as exc:
        db.rollback()

        logger.exception(
            "Document processing failed: %s",
            document_id
        )

        failed_document = db.get(Document, document_id)

        if failed_document is None:
            raise

        failed_document.status = "failed"
        failed_document.error_message = (
            str(exc)
            if isinstance(exc, ExtractionError)
            else "Document processing failed"
        )

        # Preserve previous extracted-page metadata.
        db.commit()

        db.refresh(failed_document)

        return failed_document

    # Lock document again before replacing extracted pages.
    locked_document = db.scalar(
        select(Document)
        .where(Document.id == document_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )

    if locked_document is None:
        db.rollback()
        raise DocumentConflictError(
            "Document is no longer available"
        )

    # Verify processing state has not changed.
    if locked_document.status != "processing":
        db.rollback()
        raise DocumentConflictError(
            "Document processing state has changed"
        )

    # Prevent replacement while indexing is active.
    if locked_document.indexing_status == "indexing":
        db.rollback()
        raise DocumentConflictError(
            "Document indexing is in progress"
        )

    try:
        # Delete previously extracted pages.
        db.execute(
            delete(DocumentPage).where(
                DocumentPage.document_id == document_id
            )
        )

        # Invalidate the previous document index.
        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document_id
            )
        )

        locked_document.indexing_status = "not_indexed"
        locked_document.chunk_count = 0
        locked_document.indexed_at = None
        locked_document.indexing_error = None

        # Insert newly extracted pages.
        for section in result.sections:

            page = DocumentPage(
                document_id=document_id,
                section_number=section.section_number,
                page_number=section.page_number,
                content=section.content
            )

            db.add(page)

        # Update document processing information.
        locked_document.page_count = result.page_count
        locked_document.status = "completed"
        locked_document.error_message = None
        locked_document.processed_at = datetime.now(timezone.utc)

        # Commit page replacement and index invalidation together.
        db.commit()

    except Exception:
        db.rollback()

        logger.exception(
            "Failed to replace extracted pages: %s",
            document_id
        )

        raise

    db.refresh(locked_document)

    return locked_document


def delete_document(
    db: Session,
    document: Document
) -> None:

    document_id = document.id

    # Lock document before deletion.
    locked_document = db.scalar(
        select(Document)
        .where(Document.id == document_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )

    if locked_document is None:
        db.rollback()
        raise DocumentConflictError(
            "Document is no longer available"
        )

    # Prevent deletion while processing.
    if locked_document.status == "processing":
        db.rollback()
        raise DocumentConflictError(
            "Cannot delete a document while it is processing"
        )

    # Prevent deletion while indexing.
    if locked_document.indexing_status == "indexing":
        db.rollback()
        raise DocumentConflictError(
            "Cannot delete a document while indexing is in progress"
        )

    storage_path = locked_document.storage_path

    db.delete(locked_document)

    db.commit()

    # Delete physical file after successful database deletion.
    if storage_path:
        try:
            delete_stored_file(storage_path)

        except Exception:
            logger.exception(
                "Stored file cleanup failed: %s",
                document_id
            )
