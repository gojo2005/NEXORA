"""
This file manages SQLite database connections for NEXORA.
It initializes application tables, enforces relationships,
and handles transactions for persistent research storage.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from app.config import settings

# Phase 8: Research persistence schema
from app.storage.research_schema import (
    initialize_research_schema
)


# ASGI, asyncio.to_thread and LangGraph propagate this request-local identity.
# A lost request context must fail closed instead of opening a shared database.
owner: ContextVar[str] = ContextVar("owner")


def scoped_path(path: Path) -> Path:
    return path.parent / owner.get() / path.name


def get_connection() -> sqlite3.Connection:
    """Create a SQLite database connection."""

    scoped_path(settings.DATABASE_PATH).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        str(scoped_path(settings.DATABASE_PATH)),
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


@contextmanager
def database_session() -> Iterator[sqlite3.Connection]:
    """Manage transactions and database cleanup."""

    connection = get_connection()

    try:

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


def initialize_database() -> None:
    """Create all required application tables."""

    with database_session() as connection:

        connection.execute("PRAGMA journal_mode = WAL")

        # ==========================================
        # A lost SQLite file must never reconnect to old remote data.
        connection.execute("CREATE TABLE IF NOT EXISTS namespace (id INTEGER PRIMARY KEY, value TEXT)")
        connection.execute("INSERT OR IGNORE INTO namespace VALUES (1, lower(hex(randomblob(16))))")
        connection.execute("CREATE TABLE IF NOT EXISTS vision_usage (document_id TEXT PRIMARY KEY, calls INTEGER)")
        # Workspace Table
        # ==========================================

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS workspaces (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        # ==========================================
        # Document Table
        # ==========================================

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,

                workspace_id TEXT NOT NULL,

                filename TEXT NOT NULL,

                file_hash TEXT NOT NULL,

                file_path TEXT NOT NULL,

                status TEXT NOT NULL,

                ingestion_result TEXT NOT NULL DEFAULT '{}',

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                FOREIGN KEY (workspace_id)
                    REFERENCES workspaces(id)
                    ON DELETE RESTRICT,

                UNIQUE (workspace_id, file_hash)
            )
            """
        )

        # ==========================================
        # Document Index
        # ==========================================

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
                idx_documents_workspace
            ON documents(workspace_id)
            """
        )

        # ==========================================
        # Phase 8: Research Persistence and Caching
        # ==========================================

        initialize_research_schema(connection)

def namespace() -> str:
    with database_session() as db:
        return owner.get() + ":" + db.execute("SELECT value FROM namespace WHERE id=1").fetchone()[0]
