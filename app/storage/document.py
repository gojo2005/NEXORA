"""
This file implements document database operations for NEXORA.
It stores document metadata, detects duplicate uploads and
tracks the status of each document ingestion operation.
"""

import json

from datetime import datetime, timezone

from app.storage.database import database_session


class DocumentRepository:
    """Manage persistent document records."""

    @staticmethod
    def serialize_row(row) -> dict | None:
        """Convert a SQLite row into a Python dictionary."""

        if row is None:
            return None

        result = dict(row)

        result["ingestion_result"] = json.loads(
            result["ingestion_result"]
        )

        return result

    def create(
        self,
        document_id: str,
        workspace_id: str,
        filename: str,
        file_hash: str,
        file_path: str
    ) -> dict:
        """Create a new document record."""

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        with database_session() as connection:

            connection.execute(
                """
                INSERT INTO documents (
                    id,
                    workspace_id,
                    filename,
                    file_hash,
                    file_path,
                    status,
                    ingestion_result,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    workspace_id,
                    filename,
                    file_hash,
                    file_path,
                    "processing",
                    "{}",
                    timestamp,
                    timestamp
                )
            )

        return self.get_by_id(document_id)

    def get_by_id(
        self,
        document_id: str
    ) -> dict | None:
        """Retrieve a document by its unique identifier."""

        with database_session() as connection:

            row = connection.execute(
                """
                SELECT * FROM documents
                WHERE id = ?
                """,
                (document_id,)
            ).fetchone()

        return self.serialize_row(row)

    def find_duplicate(
        self,
        workspace_id: str,
        file_hash: str
    ) -> dict | None:
        """Find an identical document within a workspace."""

        with database_session() as connection:

            row = connection.execute(
                """
                SELECT * FROM documents
                WHERE workspace_id = ?
                AND file_hash = ?
                """,
                (
                    workspace_id,
                    file_hash
                )
            ).fetchone()

        return self.serialize_row(row)

    def list_documents(
        self,
        workspace_id: str
    ) -> list[dict]:
        """Retrieve documents belonging to a workspace."""

        with database_session() as connection:

            rows = connection.execute(
                """
                SELECT * FROM documents
                WHERE workspace_id = ?
                ORDER BY created_at DESC
                """,
                (workspace_id,)
            ).fetchall()

        return [
            self.serialize_row(row)
            for row in rows
        ]

    def update_status(
        self,
        document_id: str,
        status: str,
        ingestion_result: dict
    ) -> dict | None:
        """Update processing status and ingestion statistics."""

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        with database_session() as connection:

            connection.execute(
                """
                UPDATE documents
                SET status = ?,
                    ingestion_result = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    json.dumps(ingestion_result),
                    timestamp,
                    document_id
                )
            )

        return self.get_by_id(document_id)

    def delete(
        self,
        document_id: str
    ) -> bool:
        """Delete a document record."""

        with database_session() as connection:

            cursor = connection.execute(
                """
                DELETE FROM documents
                WHERE id = ?
                """,
                (document_id,)
            )

            connection.execute("DELETE FROM vision_usage WHERE document_id IN (?, ?)",
                               (document_id, "ingestion:" + document_id))
            return cursor.rowcount > 0
