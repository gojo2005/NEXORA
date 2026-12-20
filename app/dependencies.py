
"""
This file defines reusable FastAPI dependencies for NEXORA.
It provides shared application components to API endpoints
without tightly coupling endpoints to their creation logic.
"""

from app.storage.workspace import WorkspaceRepository


def get_workspace_repository() -> WorkspaceRepository:
    """Provide a workspace repository to API endpoints."""

    return WorkspaceRepository()
