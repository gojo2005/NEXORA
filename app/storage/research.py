"""
This file implements the research persistence repository for NEXORA.
It manages research execution records, structured response storage,
status transitions, history retrieval and deletion using SQLite.
"""

from datetime import datetime, timezone
from typing import Literal

from app.storage.database import database_session

from app.schemas import ResearchResponse


# ==========================================
# Research Status Types
# ==========================================

ResearchMode = Literal["quick", "deep"]

ResearchStatus = Literal[
    "pending",
    "running",
    "completed",
    "partial",
    "failed"
]


# ==========================================
# UTC Timestamp Utility
# ==========================================

def utc_now() -> str:
    """Return the current UTC timestamp."""

    return datetime.now(
        timezone.utc
    ).isoformat(timespec="microseconds")


# ==========================================
# Research Repository
# ==========================================

class ResearchRepository:

    # ==========================================
    # Create Research Record
    # ==========================================

    def create(
        self,
        research_id: str,
        query: str,
        mode: ResearchMode = "quick",
        workspace_id: str | None = None
    ) -> dict:
        """Create a pending research execution record."""

        timestamp = utc_now()

        with database_session() as connection:

            connection.execute(
                """
                INSERT INTO research_runs (
                    id,
                    workspace_id,
                    query,
                    mode,
                    status,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    research_id,
                    workspace_id,
                    query,
                    mode,
                    "pending",
                    timestamp,
                    timestamp
                )
            )

            row = connection.execute(
                """
                SELECT *
                FROM research_runs
                WHERE id = ?
                """,
                (research_id,)
            ).fetchone()

            return dict(row)

    # ==========================================
    # Mark Research as Running
    # ==========================================

    def mark_running(
        self,
        research_id: str
    ) -> bool:
        """Transition a pending research run to running."""

        with database_session() as connection:

            cursor = connection.execute(
                """
                UPDATE research_runs
                SET
                    status = 'running',
                    updated_at = ?
                WHERE id = ?
                AND status = 'pending'
                """,
                (
                    utc_now(),
                    research_id
                )
            )

            return cursor.rowcount > 0

    # ==========================================
    # Save Final Research Response
    # ==========================================

    def save_response(
        self,
        response: ResearchResponse,
        cache_hit: bool = False,
        cached_from_research_id: str | None = None
    ) -> bool:
        """Persist the complete final research response."""

        timestamp = utc_now()

        response_json = response.model_dump_json()

        error_message = None

        if response.status == "failed":

            error_message = "; ".join(
                response.limitations
            ) or "Research execution failed."

        with database_session() as connection:

            cursor = connection.execute(
                """
                UPDATE research_runs
                SET
                    status = ?,
                    response_json = ?,
                    error_message = ?,
                    execution_time_seconds = ?,
                    cache_hit = ?,
                    cached_from_research_id = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?
                AND status IN ('pending', 'running')
                """,
                (
                    response.status,
                    response_json,
                    error_message,
                    response.metrics.execution_time_seconds,
                    int(cache_hit),
                    cached_from_research_id,
                    timestamp,
                    timestamp,
                    response.research_id
                )
            )

            return cursor.rowcount > 0

    # ==========================================
    # Mark Research as Failed
    # ==========================================

    def mark_failed(
        self,
        research_id: str,
        error_message: str,
        execution_time_seconds: float = 0.0
    ) -> bool:
        """Record an unexpected research execution failure."""

        timestamp = utc_now()

        with database_session() as connection:

            cursor = connection.execute(
                """
                UPDATE research_runs
                SET
                    status = 'failed',
                    error_message = ?,
                    execution_time_seconds = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?
                AND status IN ('pending', 'running')
                """,
                (
                    error_message,
                    execution_time_seconds,
                    timestamp,
                    timestamp,
                    research_id
                )
            )

            return cursor.rowcount > 0

    # ==========================================
    # Retrieve Research Record
    # ==========================================

    def get_by_id(
        self,
        research_id: str
    ) -> dict | None:
        """Retrieve a research execution by its unique ID."""

        with database_session() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM research_runs
                WHERE id = ?
                """,
                (research_id,)
            ).fetchone()

            if row is None:
                return None

            return dict(row)

    # ==========================================
    # Retrieve Stored Research Response
    # ==========================================

    def get_response(
        self,
        research_id: str
    ) -> ResearchResponse | None:
        """Reconstruct a stored Pydantic research response."""

        record = self.get_by_id(
            research_id
        )

        if not record:
            return None

        response_json = record.get(
            "response_json"
        )

        if not response_json:
            return None

        return ResearchResponse.model_validate_json(
            response_json
        )

    # ==========================================
    # Build History Filters
    # ==========================================

    def _build_filters(
        self,
        workspace_id: str | None = None,
        status: ResearchStatus | None = None,
        mode: ResearchMode | None = None
    ) -> tuple[str, list]:
        """Build parameterized research history filters."""

        conditions = []

        parameters = []

        if workspace_id is not None:

            conditions.append(
                "workspace_id = ?"
            )

            parameters.append(
                workspace_id
            )

        if status is not None:

            conditions.append(
                "status = ?"
            )

            parameters.append(
                status
            )

        if mode is not None:

            conditions.append(
                "mode = ?"
            )

            parameters.append(
                mode
            )

        where_clause = ""

        if conditions:

            where_clause = (
                " WHERE "
                + " AND ".join(conditions)
            )

        return where_clause, parameters

    # ==========================================
    # Retrieve Paginated Research History
    # ==========================================

    def list_runs(
        self,
        workspace_id: str | None = None,
        status: ResearchStatus | None = None,
        mode: ResearchMode | None = None,
        limit: int = 20,
        offset: int = 0
    ) -> list[dict]:
        """Retrieve research history using optional filters."""

        limit = max(
            1,
            min(limit, 100)
        )

        offset = max(
            0,
            offset
        )

        where_clause, parameters = (
            self._build_filters(
                workspace_id=workspace_id,
                status=status,
                mode=mode
            )
        )

        query = (
            """
            SELECT
                id,
                workspace_id,
                query,
                mode,
                status,
                error_message,
                execution_time_seconds,
                cache_hit,
                cached_from_research_id,
                created_at,
                updated_at,
                completed_at
            FROM research_runs
            """
            + where_clause
            + """
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            OFFSET ?
            """
        )

        parameters.extend([
            limit,
            offset
        ])

        with database_session() as connection:

            rows = connection.execute(
                query,
                parameters
            ).fetchall()

            return [
                dict(row)
                for row in rows
            ]

    # ==========================================
    # Count Research Records
    # ==========================================

    def count_runs(
        self,
        workspace_id: str | None = None,
        status: ResearchStatus | None = None,
        mode: ResearchMode | None = None
    ) -> int:
        """Count research records matching optional filters."""

        where_clause, parameters = (
            self._build_filters(
                workspace_id=workspace_id,
                status=status,
                mode=mode
            )
        )

        query = (
            "SELECT COUNT(*) FROM research_runs"
            + where_clause
        )

        with database_session() as connection:

            row = connection.execute(
                query,
                parameters
            ).fetchone()

            return int(row[0])

    # ==========================================
    # Delete Research Record
    # ==========================================

    def delete(
        self,
        research_id: str
    ) -> bool:
        """Delete a finished research execution."""

        with database_session() as connection:

            cursor = connection.execute(
                """
                DELETE FROM research_runs
                WHERE id = ?
                AND status IN (
                    'completed',
                    'partial',
                    'failed'
                )
                """,
                (research_id,)
            )

            return cursor.rowcount > 0