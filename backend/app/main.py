
from fastapi import FastAPI

from app.core.config import settings
from app.api.routes.documents import router as documents_router
from app.api.routes import ai
from app.api.routes import search
from app.api.routes import chat


app = FastAPI(
    title=f"{settings.app_name} API",
    description="AI Business Knowledge Assistant",
    version=settings.app_version
)


app.include_router(
    documents_router,
    prefix="/api/v1"
)


@app.get("/")
def root():
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "message": "Welcome to KnowledgeHQ API"
    }


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "healthy",
        "service": settings.app_name
    }

app.include_router(
    ai.router,
    prefix="/api/v1"
)

app.include_router(
    search.router,
    prefix="/api/v1"
)

app.include_router(
    chat.router,
    prefix="/api/v1"
)