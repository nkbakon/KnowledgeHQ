from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.schemas.search import (
    SemanticSearchRequest,
    SemanticSearchResponse,
    SearchStatsResponse
)

from app.services.retrieval_service import (
    RetrievalService,
    RetrievalServiceError
)

from app.services.embedding_service import (
    EmbeddingServiceError,
    EmbeddingConfigurationError,
    EmbeddingRateLimitError
)


router = APIRouter(
    prefix="/search",
    tags=["Search"]
)


@router.post(
    "/semantic",
    response_model=SemanticSearchResponse
)
def semantic_search(
    request: SemanticSearchRequest,
    db: Session = Depends(get_db)
):

    service = RetrievalService()

    try:

        return service.search(
            db=db,
            request=request
        )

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

    except RetrievalServiceError as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        ) from exc


@router.get(
    "/stats",
    response_model=SearchStatsResponse
)
def search_stats(
    db: Session = Depends(get_db)
):

    service = RetrievalService()

    return service.get_stats(db)
