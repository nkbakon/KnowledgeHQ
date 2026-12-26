from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.schemas.document import DocumentCreate


def create_document(
    db: Session,
    data: DocumentCreate
) -> Document:

    document = Document(
        **data.model_dump()
    )

    db.add(document)
    db.commit()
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


def delete_document(
    db: Session,
    document: Document
) -> None:

    db.delete(document)
    db.commit()
