
from fastapi import FastAPI

app = FastAPI(
    title="KnowledgeHQ API",
    description="AI Business Knowledge Assistant",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "name": "KnowledgeHQ",
        "version": "1.0.0",
        "message": "Welcome to KnowledgeHQ API"
    }


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "healthy",
        "service": "KnowledgeHQ API"
    }
