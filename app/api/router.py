"""
This file acts as the central API router of NEXORA.
It combines health, research, workspace and document routes
into a unified interface registered by the FastAPI application.
"""

from fastapi import APIRouter

from app.api.health import router as health_router

from app.api.research import router as research_router
from app.api.reports import router as reports_router

from app.api.workspaces import router as workspace_router

from app.api.documents import router as document_router


api_router = APIRouter()


api_router.include_router(health_router)

api_router.include_router(research_router)
api_router.include_router(reports_router)

api_router.include_router(workspace_router)

api_router.include_router(document_router)
