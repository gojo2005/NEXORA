
"""
This file serves as the entry point of the NEXORA FastAPI backend.
It initializes application resources, registers API routers,
and manages communication between the frontend and backend.
"""

import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI

from app.config import settings
from app.api.router import api_router
from app.security import SessionAccess, router as session_router
from app.storage import sessions
from app.utils.logger import get_logger

logger = get_logger(__name__)


async def clean_sessions() -> None:
    while True:
        try:
            await asyncio.to_thread(sessions.sweep)
        except Exception as exc:
            logger.warning("Session cleanup deferred (%s).", type(exc).__name__)
        await asyncio.sleep(300)


# ==========================================
# Application Lifecycle
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown operations."""

    # Create required storage directories
    settings.create_directories()

    sessions.initialize_registry()
    cleanup = asyncio.create_task(clean_sessions())
    print("NEXORA backend started successfully.")

    try:
        yield

    finally:
        cleanup.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup
        print("NEXORA backend shutting down.")


# ==========================================
# FastAPI Application
# ==========================================

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Multi-Agent Multimodal Deep Research Platform",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)


# Register all modular API endpoints
app.add_middleware(SessionAccess)
app.include_router(session_router)
app.include_router(api_router)


# ==========================================
# Root Endpoint
# ==========================================

@app.get("/", tags=["General"])
def root():
    """Return basic application information."""

    return {
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "description": "Agentic Multimodal Deep Research Platform",
        "status": "running"
    }
