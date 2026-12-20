"""
This file implements workspace CRUD operations for NEXORA.
It manages SQLite workspace records and atomically invalidates
associated research cache entries during workspace deletion.
"""

from uuid import uuid4
from datetime import datetime, timezone

from app.storage.database import database_session

from app.schemas import (
    WorkspaceCreate,
    WorkspaceUpdate,
    WorkspaceResponse
)


class WorkspaceRepository:
    """Manage workspace database operations."""

    def create(
        self,
        data: WorkspaceCreate
    ) -> WorkspaceResponse:

        workspace_id = str(uuid4())

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        description = data.description or ""

        with database_session() as connection:

            connection.execute(
                """
                INSERT INTO workspaces (
                    id,
                    name,
                    description,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    data.name,
                    description,
                    timestamp,
                    timestamp
                )
            )

        return WorkspaceResponse(
            id=workspace_id,
            name=data.name,
            description=description,
            created_at=timestamp,
            updated_at=timestamp
        )

    def get_all(
        self,
        limit: int = 20,
        offset: int = 0
    ) -> list[WorkspaceResponse]:

        with database_session() as connection:

            rows = connection.execute(
                """
                SELECT * FROM workspaces
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset)
            ).fetchall()

        return [
            WorkspaceResponse(**dict(row))
            for row in rows
        ]

    def get_by_id(
        self,
        workspace_id: str
    ) -> WorkspaceResponse | None:

        with database_session() as connection:

            row = connection.execute(
                """
                SELECT * FROM workspaces
                WHERE id = ?
                """,
                (workspace_id,)
            ).fetchone()

        if row is None:

            return None

        return WorkspaceResponse(**dict(row))

    def update(
        self,
        workspace_id: str,
        data: WorkspaceUpdate
    ) -> WorkspaceResponse | None:

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        with database_session() as connection:

            connection.execute(
                """
                UPDATE workspaces
                SET
                    name = COALESCE(?, name),
                    description = COALESCE(?, description),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    data.name,
                    data.description,
                    timestamp,
                    workspace_id
                )
            )

            row = connection.execute(
                """
                SELECT * FROM workspaces
                WHERE id = ?
                """,
                (workspace_id,)
            ).fetchone()

        if row is None:

            return None

        return WorkspaceResponse(**dict(row))

    # ==========================================
    # Delete Workspace and Associated Cache
    # ==========================================

    def delete(
        self,
        workspace_id: str
    ) -> bool:

        with database_session() as connection:

            # Delete the workspace.
            # Foreign key constraints prevent deletion
            # while associated documents still exist.

            cursor = connection.execute(
                """
                DELETE FROM workspaces
                WHERE id = ?
                """,
                (workspace_id,)
            )

            if cursor.rowcount == 0:

                return False

            # Remove associated research cache entries.

            cache_cursor = connection.execute(
                """
                DELETE FROM research_cache
                WHERE workspace_id = ?
                """,
                (workspace_id,)
            )

            deleted_entries = cache_cursor.rowcount

            # Update persistent cache statistics.

            if deleted_entries > 0:

                connection.execute(
                    """
                    UPDATE cache_statistics
                    SET total_invalidations =
                        total_invalidations + ?
                    WHERE id = 1
                    """,
                    (deleted_entries,)
                )

            return True