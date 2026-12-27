import logging
from datetime import datetime, timezone

from fastapi import UploadFile
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_page import DocumentPage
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

    if not document.storage_path:
        raise DocumentConflictError(
            "This document has no uploaded file"
        )

    # Atomically claim the document for processing.
    statement = (
        update(Document)
        .where(
            Document.id == document_id,
            Document.status.in_(
                ["pending", "failed", "completed"]
            )
        )
        .values(
            status="processing",
            error_message=None,
            processed_at=None,
            page_count=None
        )
        .returning(Document.id)
    )

    claimed_id = db.execute(statement).scalar_one_or_none()

    if claimed_id is None:
        db.rollback()

        raise DocumentConflictError(
            "Document is already processing or unavailable"
        )

    db.execute(
        delete(DocumentPage).where(
            DocumentPage.document_id == document_id
        )
    )

    db.commit()

    try:
        path = resolve_storage_path(document.storage_path)

        if not path.is_file():
            raise ExtractionError(
                "Uploaded file could not be found"
            )

        result = extract_document(
            path,
            document.file_type
        )

        for section in result.sections:

            page = DocumentPage(
                document_id=document_id,
                section_number=section.section_number,
                page_number=section.page_number,
                content=section.content
            )

            db.add(page)

        document.page_count = result.page_count
        document.status = "completed"
        document.error_message = None
        document.processed_at = datetime.now(timezone.utc)

        db.commit()

    except Exception as exc:
        db.rollback()

        logger.exception(
            "Document processing failed: %s",
            document_id
        )

        document = db.get(Document, document_id)

        if document is None:
            raise

        document.status = "failed"
        document.page_count = None
        document.processed_at = None

        document.error_message = (
            str(exc)
            if isinstance(exc, ExtractionError)
            else "Document processing failed"
        )

        db.commit()

    db.refresh(document)

    return document

def delete_document(
    db: Session,
    document: Document
) -> None:

    document_id = document.id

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

    if locked_document.status == "processing":
        db.rollback()
        raise DocumentConflictError(
            "Cannot delete a document while it is processing"
        )

    storage_path = locked_document.storage_path

    db.delete(locked_document)
    db.commit()

    if storage_path:
        try:
            delete_stored_file(storage_path)
        except Exception:
            logger.exception(
                "Stored file cleanup failed: %s",
                document_id
            )