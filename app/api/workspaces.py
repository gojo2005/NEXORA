"""
This file defines the workspace REST API endpoints of NEXORA.
It exposes workspace CRUD operations and handles validation,
missing workspaces and document dependency conflicts.
"""

import sqlite3

from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Response,
    status
)

from app.dependencies import get_workspace_repository

from app.storage.workspace import WorkspaceRepository

from app.schemas import (
    WorkspaceCreate,
    WorkspaceUpdate,
    WorkspaceResponse
)


router = APIRouter(
    prefix="/workspaces",
    tags=["Workspaces"]
)


# Reusable dependency type

RepositoryDependency = Annotated[
    WorkspaceRepository,
    Depends(get_workspace_repository)
]


# ==========================================
# CREATE
# ==========================================

@router.post(
    "",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED
)
def create_workspace(
    request: WorkspaceCreate,
    repository: RepositoryDependency
) -> WorkspaceResponse:

    return repository.create(request)


# ==========================================
# READ ALL
# ==========================================

@router.get(
    "",
    response_model=list[WorkspaceResponse]
)
def list_workspaces(
    repository: RepositoryDependency,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0)
) -> list[WorkspaceResponse]:

    return repository.get_all(
        limit=limit,
        offset=offset
    )


# ==========================================
# READ ONE
# ==========================================

@router.get(
    "/{workspace_id}",
    response_model=WorkspaceResponse
)
def get_workspace(
    workspace_id: str,
    repository: RepositoryDependency
) -> WorkspaceResponse:

    workspace = repository.get_by_id(
        workspace_id
    )

    if workspace is None:

        raise HTTPException(
            status_code=404,
            detail="Workspace not found."
        )

    return workspace


# ==========================================
# UPDATE
# ==========================================

@router.patch(
    "/{workspace_id}",
    response_model=WorkspaceResponse
)
def update_workspace(
    workspace_id: str,
    request: WorkspaceUpdate,
    repository: RepositoryDependency
) -> WorkspaceResponse:

    if request.name is None and request.description is None:

        raise HTTPException(
            status_code=400,
            detail="Provide at least one field to update."
        )

    workspace = repository.update(
        workspace_id,
        request
    )

    if workspace is None:

        raise HTTPException(
            status_code=404,
            detail="Workspace not found."
        )

    return workspace


# ==========================================
# DELETE
# ==========================================

@router.delete(
    "/{workspace_id}",
    status_code=status.HTTP_204_NO_CONTENT
)
def delete_workspace(
    workspace_id: str,
    repository: RepositoryDependency
) -> Response:

    try:

        deleted = repository.delete(
            workspace_id
        )

    except sqlite3.IntegrityError as error:

        # SQLite implements ON DELETE RESTRICT with a trigger.
        if error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY or (
            error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_TRIGGER
            and str(error) == "FOREIGN KEY constraint failed"
        ):

            raise HTTPException(
                status_code=409,
                detail=(
                    "Workspace contains documents. "
                    "Delete its documents before "
                    "deleting the workspace."
                )
            ) from error

        raise

    if not deleted:

        raise HTTPException(
            status_code=404,
            detail="Workspace not found."
        )

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )
