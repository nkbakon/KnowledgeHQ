import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from google.genai import errors

from pydantic import ValidationError

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.schemas.chat import (
    ChatRequest,
    ChatResponse
)

from app.services.rag_service import (
    RAGService
)

from app.services.context_service import (
    ContextServiceError
)

from app.services.retrieval_service import (
    RetrievalServiceError
)

from app.services.embedding_service import (
    EmbeddingServiceError,
    EmbeddingConfigurationError,
    EmbeddingRateLimitError
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


@router.post(
    "",
    response_model=ChatResponse
)
def chat(
    request: ChatRequest,
    db: Session = Depends(get_db)
):

    service = RAGService()

    try:

        return service.answer_question(
            db=db,
            request=request
        )

    except EmbeddingConfigurationError as exc:

        raise HTTPException(
            status_code=503,
            detail="AI service is not configured"
        ) from exc

    except EmbeddingRateLimitError as exc:

        raise HTTPException(
            status_code=429,
            detail="AI request limit exceeded"
        ) from exc

    except EmbeddingServiceError as exc:

        raise HTTPException(
            status_code=502,
            detail="Unable to generate query embedding"
        ) from exc

    except RetrievalServiceError as exc:

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve company information"
        ) from exc

    except ContextServiceError as exc:

        raise HTTPException(
            status_code=422,
            detail="Unable to fit question into context budget"
        ) from exc

    except errors.APIError as exc:

        logger.warning(
            "Gemini request failed with code %s",
            exc.code
        )

        if exc.code == 429:

            raise HTTPException(
                status_code=429,
                detail="AI request limit exceeded"
            ) from exc

        if exc.code in (401, 403):

            raise HTTPException(
                status_code=503,
                detail="AI provider configuration error"
            ) from exc

        raise HTTPException(
            status_code=502,
            detail="AI provider request failed"
        ) from exc

    except (ValidationError, RuntimeError) as exc:

        logger.warning(
            "RAG generation failed: %s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=502,
            detail="Unable to generate a valid AI response"
        ) from exc
