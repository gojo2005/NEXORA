"""
This file implements persistent research caching for NEXORA.
It manages cached response lookup, expiration, invalidation
and cache performance statistics using SQLite.
"""

from datetime import datetime, timezone, timedelta

from app.config import settings
from app.storage import redis_cache
from app.storage.database import database_session

from app.schemas import ResearchResponse

from pydantic import ValidationError


# ==========================================
# UTC Timestamp Utility
# ==========================================

def utc_now() -> str:
    """Return the current UTC timestamp."""

    return datetime.now(
        timezone.utc
    ).isoformat(timespec="microseconds")


# ==========================================
# Cache Repository
# ==========================================

class CacheRepository:

    # ==========================================
    # Retrieve Cached Response
    # ==========================================

    def get(
        self,
        cache_key: str
    ) -> ResearchResponse | None:
        """Retrieve a valid cached research response."""

        timestamp = utc_now()
        name = redis_cache.key("response", cache_key)
        cached = redis_cache.execute("get", name)
        # SQLite is the admission ledger. Deletions and invalidations take
        # effect even if Redis is unreachable during a workspace change.
        with database_session() as connection:
            connection.execute("DELETE FROM research_cache WHERE expires_at <= ?", (timestamp,))

            # Retrieve the associated research response.

            row = connection.execute(
                """
                SELECT
                    r.status, r.id, CASE WHEN ? IS NULL THEN r.response_json END AS response_json
                FROM research_cache AS c
                INNER JOIN research_runs AS r
                    ON c.research_id = r.id
                WHERE c.cache_key = ?
                AND c.expires_at > ?
                AND r.status IN ('completed', 'partial') AND r.cache_hit = 0
                """,
                (
                    1 if cached else None,
                    cache_key,
                    timestamp
                )
            ).fetchone()

            response = None

            if row and cached:
                try:
                    candidate = ResearchResponse.model_validate_json(cached)
                    if (candidate.research_id == row["id"] and candidate.status == row["status"]
                            and candidate.is_cacheable()):
                        response = candidate
                except ValidationError:
                    pass
                if response is None:
                    row = connection.execute("SELECT status, response_json FROM research_runs WHERE id=?",
                                             (row["id"],)).fetchone()
            if row and row["response_json"]:

                try:

                    response = (
                        ResearchResponse.model_validate_json(
                            row["response_json"]
                        )
                    )

                    if response.status != row["status"] or not response.is_cacheable():
                        response = None

                except ValidationError:

                    # Remove incompatible or corrupted entries.

                    connection.execute(
                        """
                        DELETE FROM research_cache
                        WHERE cache_key = ?
                        """,
                        (cache_key,)
                    )

            # ==========================================
            # Cache Miss
            # ==========================================

            if response is None:

                connection.execute(
                    """
                    UPDATE cache_statistics
                    SET total_misses = total_misses + 1
                    WHERE id = 1
                    """
                )

                return None

            # ==========================================
            # Cache Hit
            # ==========================================

            connection.execute(
                """
                UPDATE research_cache
                SET
                    hit_count = hit_count + 1,
                    last_accessed_at = ?
                WHERE cache_key = ?
                """,
                (
                    timestamp,
                    cache_key
                )
            )

            connection.execute(
                """
                UPDATE cache_statistics
                SET total_hits = total_hits + 1
                WHERE id = 1
                """
            )

            return response

    # ==========================================
    # Store Cached Response
    # ==========================================

    def set(
        self,
        cache_key: str,
        research_id: str,
        ttl_seconds: int
    ) -> bool:
        """Validate the stored original before admitting it to the cache."""

        if ttl_seconds <= 0:

            raise ValueError(
                "Cache TTL must be greater than zero."
            )

        now = datetime.now(timezone.utc)

        created_at = now.isoformat(
            timespec="microseconds"
        )

        expires_at = (
            now + timedelta(seconds=ttl_seconds)
        ).isoformat(timespec="microseconds")

        with database_session() as connection:

            # Verify that the original research exists
            # and has completed successfully.

            record = connection.execute(
                """
                SELECT
                    workspace_id,
                    status,
                    response_json,
                    cache_hit
                FROM research_runs
                WHERE id = ?
                """,
                (research_id,)
            ).fetchone()

            if record is None:

                return False

            if record["cache_hit"] or not record["response_json"]:
                return False
            try:
                original = ResearchResponse.model_validate_json(record["response_json"])
            except ValidationError:
                return False
            if original.status != record["status"] or not original.is_cacheable():
                return False

            connection.execute(
                """
                INSERT INTO research_cache (
                    cache_key,
                    research_id,
                    workspace_id,
                    created_at,
                    expires_at,
                    hit_count
                )
                VALUES (?, ?, ?, ?, ?, 0)

                ON CONFLICT(cache_key)
                DO UPDATE SET

                    research_id = excluded.research_id,

                    workspace_id = excluded.workspace_id,

                    created_at = excluded.created_at,

                    expires_at = excluded.expires_at,

                    last_accessed_at = NULL,

                    hit_count = 0
                """,
                (
                    cache_key,
                    research_id,
                    record["workspace_id"],
                    created_at,
                    expires_at
                )
            )

            # Bound only the cache index. Original research history stays intact.
            connection.execute("DELETE FROM research_cache WHERE expires_at <= ?", (created_at,))
            connection.execute(
                """
                DELETE FROM research_cache WHERE rowid IN (
                    SELECT rowid FROM research_cache
                    ORDER BY COALESCE(last_accessed_at, created_at) DESC, created_at DESC, rowid DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (settings.CACHE_MAX_ENTRIES,)
            )

            connection.execute(
                """
                UPDATE cache_statistics
                SET total_writes = total_writes + 1
                WHERE id = 1
                """
            )

        if settings.REDIS_ENABLED:
            redis_cache.execute("set", redis_cache.key("response", cache_key), record["response_json"], ex=ttl_seconds)
        return True

    # ==========================================
    # Invalidate Individual Cache Entry
    # ==========================================

    def invalidate(
        self,
        cache_key: str
    ) -> bool:
        """Remove a specific cached response."""

        with database_session() as connection:

            cursor = connection.execute(
                """
                DELETE FROM research_cache
                WHERE cache_key = ?
                """,
                (cache_key,)
            )

            deleted = cursor.rowcount

            if deleted:

                connection.execute(
                    """
                    UPDATE cache_statistics
                    SET total_invalidations =
                        total_invalidations + ?
                    WHERE id = 1
                    """,
                    (deleted,)
                )

            return deleted > 0

    # ==========================================
    # Invalidate Workspace Cache
    # ==========================================

    def invalidate_workspace(
        self,
        workspace_id: str
    ) -> int:
        """Remove cached responses for a workspace."""

        with database_session() as connection:

            cursor = connection.execute(
                """
                DELETE FROM research_cache
                WHERE workspace_id = ?
                """,
                (workspace_id,)
            )

            deleted = cursor.rowcount

            if deleted:

                connection.execute(
                    """
                    UPDATE cache_statistics
                    SET total_invalidations =
                        total_invalidations + ?
                    WHERE id = 1
                    """,
                    (deleted,)
                )

            return deleted

    # ==========================================
    # Remove Expired Cache Entries
    # ==========================================

    def cleanup_expired(self) -> int:
        """Delete all expired cached responses."""

        with database_session() as connection:

            cursor = connection.execute(
                """
                DELETE FROM research_cache
                WHERE expires_at <= ?
                """,
                (utc_now(),)
            )

            return cursor.rowcount

    # ==========================================
    # Clear Entire Cache
    # ==========================================

    def clear(self) -> int:
        """Delete all cached research responses."""

        with database_session() as connection:

            cursor = connection.execute(
                """
                DELETE FROM research_cache
                """
            )

            deleted = cursor.rowcount

            if deleted:

                connection.execute(
                    """
                    UPDATE cache_statistics
                    SET total_invalidations =
                        total_invalidations + ?
                    WHERE id = 1
                    """,
                    (deleted,)
                )

            return deleted

    # ==========================================
    # Retrieve Cache Statistics
    # ==========================================

    def get_statistics(self) -> dict:
        """Return persistent cache performance metrics."""

        timestamp = utc_now()

        with database_session() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM cache_statistics
                WHERE id = 1
                """
            ).fetchone()

            counts = connection.execute(
                """
                SELECT

                    COUNT(*) AS total_entries,

                    COALESCE(
                        SUM(
                            CASE
                                WHEN expires_at > ?
                                THEN 1
                                ELSE 0
                            END
                        ),
                        0
                    ) AS active_entries

                FROM research_cache
                """,
                (timestamp,)
            ).fetchone()

            hits = row["total_hits"]

            misses = row["total_misses"]

            total_requests = hits + misses

            hit_rate = (
                hits / total_requests * 100
                if total_requests
                else 0.0
            )

            return {
                "total_hits": hits,

                "total_misses": misses,

                "total_requests": total_requests,

                "total_writes": row["total_writes"],

                "total_invalidations": (
                    row["total_invalidations"]
                ),

                "total_entries": counts["total_entries"],

                "active_entries": counts["active_entries"],

                "expired_entries": (
                    counts["total_entries"]
                    - counts["active_entries"]
                ),

                "hit_rate": round(hit_rate, 2)
            }