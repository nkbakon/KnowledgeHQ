from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.schemas.ai import (
    GenerateRequest,
    GenerateResponse,
    AskRequest,
    AskResponse
)

from app.services.gemini_service import (
    GeminiService,
    GeminiServiceError,
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiInputLimitError
)

from app.services import knowledge_service


router = APIRouter(
    prefix="/ai",
    tags=["AI"]
)


def handle_gemini_error(
    exc: GeminiServiceError
) -> HTTPException:

    if isinstance(exc, GeminiConfigurationError):
        return HTTPException(
            status_code=503,
            detail=str(exc)
        )

    if isinstance(exc, GeminiRateLimitError):
        return HTTPException(
            status_code=429,
            detail=str(exc)
        )

    if isinstance(exc, GeminiInputLimitError):
        return HTTPException(
            status_code=413,
            detail=str(exc)
        )

    return HTTPException(
        status_code=502,
        detail=str(exc)
    )


@router.post(
    "/generate",
    response_model=GenerateResponse
)
def generate_text(
    data: GenerateRequest
):

    try:

        gemini = GeminiService()

        try:

            result = gemini.generate(
                prompt=data.prompt,
                system_instruction=(
                    "You are a helpful AI assistant. "
                    "Provide clear and concise answers."
                )
            )

        finally:
            gemini.close()

        return GenerateResponse(
            answer=result.text,
            model=result.model,
            usage=result.usage
        )

    except GeminiServiceError as exc:
        raise handle_gemini_error(exc) from exc


@router.post(
    "/ask",
    response_model=AskResponse
)
def ask_question(
    data: AskRequest,
    db: Session = Depends(get_db)
):

    try:

        return knowledge_service.ask_question(
            db,
            data
        )

    except knowledge_service.DocumentNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc

    except knowledge_service.DocumentNotReadyError as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc)
        ) from exc

    except knowledge_service.ContextLimitError as exc:

        raise HTTPException(
            status_code=413,
            detail=str(exc)
        ) from exc

    except knowledge_service.NoContextError as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc)
        ) from exc

    except GeminiServiceError as exc:

        raise handle_gemini_error(exc) from exc
