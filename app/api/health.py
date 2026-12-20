
"""
This file defines the health check endpoint of NEXORA.
It allows clients and monitoring systems to verify
whether the FastAPI backend is running successfully.
"""

from fastapi import APIRouter

from app.config import settings
from app.schemas import HealthResponse


# Create a router for health-related endpoints
router = APIRouter(
    tags=["Health"]
)


@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check() -> HealthResponse:
    """Return the current backend health status."""

    return HealthResponse(
        status="healthy",
        environment=settings.APP_ENV,
        max_upload_size_mb=settings.MAX_UPLOAD_SIZE_MB,
        max_pdf_pages=settings.MAX_PDF_PAGES,
    )


@router.get("/providers")
def provider_status() -> dict[str, str]:
    """Report configuration only, avoiding billable probes and key disclosure."""
    from app.storage import redis_cache

    configured = {
        "Pinecone": settings.PINECONE_API_KEY,
        "Groq": settings.GROQ_API_KEY,
        f"Reranking · {settings.RERANK_PROVIDER}": settings.rerank_configured,
        "OpenRouter vision": settings.VISION_OPENROUTER_FALLBACK and settings.OPENROUTER_API_KEY,
        "Gemini vision": (settings.VISION_GEMINI_FALLBACK or settings.VISION_PROVIDER == "gemini")
                         and settings.GOOGLE_API_KEY,
    }
    return {"Redis": redis_cache.status(), **{k: "Configured" if v else "Inactive" for k, v in configured.items()}}
