"""
This file defines the SQLite persistence schema for NEXORA research.
It creates tables and indexes for research execution history,
cached responses and persistent cache statistics.
"""

import sqlite3


# ==========================================
# Research Persistence Schema
# ==========================================

def initialize_research_schema(
    connection: sqlite3.Connection
) -> None:
    """Create research persistence tables and indexes."""

    # ==========================================
    # Table 1: Research Execution History
    # ==========================================

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS research_runs (

            id TEXT PRIMARY KEY,

            workspace_id TEXT,

            query TEXT NOT NULL,

            mode TEXT NOT NULL
                CHECK (mode IN ('quick', 'deep')),

            status TEXT NOT NULL
                CHECK (
                    status IN (
                        'pending',
                        'running',
                        'completed',
                        'partial',
                        'failed'
                    )
                ),

            response_json TEXT,

            error_message TEXT,

            execution_time_seconds REAL
                NOT NULL DEFAULT 0,

            cache_hit INTEGER NOT NULL DEFAULT 0
                CHECK (cache_hit IN (0, 1)),

            cached_from_research_id TEXT,

            created_at TEXT NOT NULL,

            updated_at TEXT NOT NULL,

            completed_at TEXT

        )
        """
    )

    # ==========================================
    # Research History Indexes
    # ==========================================

    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS
        idx_research_runs_workspace
        ON research_runs (
            workspace_id,
            created_at DESC
        )
        """
    )

    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS
        idx_research_runs_status
        ON research_runs (status)
        """
    )

    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS
        idx_research_runs_created_at
        ON research_runs (created_at DESC)
        """
    )

    # ==========================================
    # Table 2: Research Response Cache
    # ==========================================

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS research_cache (

            cache_key TEXT PRIMARY KEY,

            research_id TEXT NOT NULL,

            workspace_id TEXT,

            created_at TEXT NOT NULL,

            expires_at TEXT NOT NULL,

            last_accessed_at TEXT,

            hit_count INTEGER NOT NULL DEFAULT 0,

            FOREIGN KEY (research_id)
                REFERENCES research_runs (id)
                ON DELETE CASCADE

        )
        """
    )

    # ==========================================
    # Research Cache Indexes
    # ==========================================

    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS
        idx_research_cache_expiry
        ON research_cache (expires_at)
        """
    )

    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS
        idx_research_cache_workspace
        ON research_cache (workspace_id)
        """
    )

    # ==========================================
    # Table 3: Global Cache Statistics
    # ==========================================

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_statistics (

            id INTEGER PRIMARY KEY
                CHECK (id = 1),

            total_hits INTEGER NOT NULL DEFAULT 0,

            total_misses INTEGER NOT NULL DEFAULT 0,

            total_writes INTEGER NOT NULL DEFAULT 0,

            total_invalidations INTEGER NOT NULL DEFAULT 0

        )
        """
    )

    # Initialize a single global statistics row.

    connection.execute(
        """
        INSERT OR IGNORE INTO cache_statistics (id)
        VALUES (1)
        """
    )