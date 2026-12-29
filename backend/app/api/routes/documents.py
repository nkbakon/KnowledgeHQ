
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status
)

from fastapi.encoders import jsonable_encoder
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.db.session import get_db

from app.schemas.document import (
    DocumentCreate,
    DocumentResponse,
    DocumentPageResponse
)

from app.services import document_service

from app.services.storage_service import (
    StorageError,
    FileTooLargeError
)

from fastapi import Query

from app.schemas.indexing import (
    IndexResponse,
    IndexStatusResponse,
    ChunkListResponse
)

from app.services import indexing_service

from app.services.embedding_service import (
    EmbeddingServiceError,
    EmbeddingConfigurationError,
    EmbeddingRateLimitError
)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED
)
def create_document(
    title: Annotated[
        str,
        Form(min_length=1, max_length=255)
    ],
    file: Annotated[UploadFile, File()],
    description: Annotated[
        str | None,
        Form(max_length=5000)
    ] = None,
    db: Session = Depends(get_db)
):

    try:
        data = DocumentCreate(
            title=title,
            description=description
        )

        return document_service.create_document(
            db,
            data,
            file
        )

    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=jsonable_encoder(
                exc.errors(include_context=False)
            )
        ) from exc

    except FileTooLargeError as exc:
        raise HTTPException(
            status_code=413,
            detail=str(exc)
        ) from exc

    except StorageError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    finally:
        file.file.close()

@router.get(
    "",
    response_model=list[DocumentResponse]
)
def list_documents(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    return document_service.get_documents(
        db,
        skip,
        limit
    )

@router.get(
    "/{document_id}",
    response_model=DocumentResponse
)
def get_document(
    document_id: int,
    db: Session = Depends(get_db)
):

    document = document_service.get_document(
        db,
        document_id
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    return document

@router.post(
    "/{document_id}/process",
    response_model=DocumentResponse
)
def process_document(
    document_id: int,
    db: Session = Depends(get_db)
):

    document = document_service.get_document(
        db,
        document_id
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    try:
        return document_service.process_document(
            db,
            document
        )

    except document_service.DocumentConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc)
        ) from exc

@router.get(
    "/{document_id}/pages",
    response_model=list[DocumentPageResponse]
)
def get_document_pages(
    document_id: int,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db)
):

    document = document_service.get_document(
        db,
        document_id
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    if document.status != "completed":
        raise HTTPException(
            status_code=409,
            detail="Document extraction is not completed"
        )

    return document_service.get_document_pages(
        db,
        document_id,
        skip,
        limit
    )

@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT
)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db)
):

    document = document_service.get_document(
        db,
        document_id
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    try:
        document_service.delete_document(
            db,
            document
        )

    except document_service.DocumentConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc)
        ) from exc

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )


@router.post(
    "/{document_id}/index",
    response_model=IndexResponse
)
def index_document(
    document_id: int,
    db: Session = Depends(get_db)
):

    try:

        return indexing_service.index_document(
            db,
            document_id
        )

    except indexing_service.IndexDocumentNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc

    except (
        indexing_service.IndexDocumentNotReadyError,
        indexing_service.IndexInProgressError,
        indexing_service.IndexContentChangedError
    ) as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc)
        ) from exc

    except indexing_service.IndexLimitError as exc:

        raise HTTPException(
            status_code=413,
            detail=str(exc)
        ) from exc

    except EmbeddingConfigurationError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    except EmbeddingRateLimitError as exc:

        raise HTTPException(
            status_code=429,
            detail=str(exc)
        ) from exc

    except EmbeddingServiceError as exc:

        raise HTTPException(
            status_code=502,
            detail=str(exc)
        ) from exc

    except indexing_service.IndexingServiceError as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc


@router.get(
    "/{document_id}/index-status",
    response_model=IndexStatusResponse
)
def get_index_status(
    document_id: int,
    db: Session = Depends(get_db)
):

    try:

        return indexing_service.get_index_status(
            db,
            document_id
        )

    except indexing_service.IndexDocumentNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc


@router.get(
    "/{document_id}/chunks",
    response_model=ChunkListResponse
)
def get_document_chunks(
    document_id: int,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db)
):

    try:

        return indexing_service.get_document_chunks(
            db,
            document_id,
            offset,
            limit
        )

    except indexing_service.IndexDocumentNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc
