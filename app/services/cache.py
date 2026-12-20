"""
This file implements the research caching service for NEXORA.
It generates deterministic cache keys, detects workspace document
changes and manages cache lookup, expiration and invalidation.
"""

import hashlib
import json

from typing import Literal

from app.config import settings

from app.storage.database import database_session, namespace

from app.storage.cache import CacheRepository

from app.schemas import ResearchResponse

from app.utils.logger import get_logger


logger = get_logger(__name__)


# ==========================================
# Cache Configuration
# ==========================================

CACHE_PIPELINE_VERSION = "3"


class WorkspaceNotFound(ValueError):
    """Requested workspace is unavailable to the current anonymous session."""


def generate_hash(payload: dict | list) -> str:
    """Generate a deterministic SHA-256 hash."""

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# ==========================================
# Workspace Document Fingerprint
# ==========================================

def get_workspace_fingerprint(
    workspace_id: str | None
) -> str:
    """Generate a fingerprint of workspace document state."""

    if workspace_id is None:

        return "no-workspace"

    with database_session() as connection:

        workspace = connection.execute(
            """
            SELECT id
            FROM workspaces
            WHERE id = ?
            """,
            (workspace_id,)
        ).fetchone()

        if workspace is None:

            raise WorkspaceNotFound(
                "Requested workspace does not exist."
            )

        documents = connection.execute(
            """
            SELECT

                id,

                filename,

                file_hash,

                status,

                updated_at

            FROM documents

            WHERE workspace_id = ?

            ORDER BY id
            """,
            (workspace_id,)
        ).fetchall()

        document_state = [

            {
                "document_id": row["id"],

                "filename": row["filename"],

                "file_hash": row["file_hash"],

                "status": row["status"],

                "updated_at": row["updated_at"]
            }

            for row in documents
        ]

    return generate_hash(
        document_state
    )


# ==========================================
# Research Cache Key
# ==========================================

def generate_cache_key(
    query: str,
    mode: Literal["quick", "deep"] = "quick",
    workspace_id: str | None = None
) -> str:
    """Generate a workspace-aware research cache key."""

    payload = {

        "tenant": namespace(),
        "collection": settings.PINECONE_INDEX,
        "embedding": settings.EMBEDDING_MODEL,
        "reranker": settings.RERANK_PROVIDER,
        "reranking_configured": settings.rerank_configured,
        "query": query.strip(),

        "mode": mode,

        "workspace_id": workspace_id,

        "workspace_fingerprint": (
            get_workspace_fingerprint(
                workspace_id
            )
        ),

        "text_model": settings.GROQ_MODEL,
        "vision_provider": settings.VISION_PROVIDER,
        "vision_model": settings.GROQ_VISION_MODEL,
        "gemini_model": settings.GEMINI_MODEL,
        "gemini_fallback": settings.VISION_GEMINI_FALLBACK,
        "pipeline_version": (
            CACHE_PIPELINE_VERSION
        )
    }

    if workspace_id and settings.VISION_OPENROUTER_FALLBACK and settings.OPENROUTER_API_KEY:
        payload["openrouter_vision_model"] = settings.OPENROUTER_VISION_MODEL

    return generate_hash(payload)


# ==========================================
# Cache TTL Selection
# ==========================================

def get_cache_ttl(
    mode: Literal["quick", "deep"]
) -> int:
    """Return the configured TTL for a research mode."""

    return settings.CACHE_TTL


# ==========================================
# Research Cache Service
# ==========================================

class ResearchCacheService:

    def __init__(self):

        self.repository = CacheRepository()

    # ==========================================
    # Retrieve Cached Research
    # ==========================================

    def get_cached_response(
        self,
        cache_key: str
    ) -> ResearchResponse | None:
        """Retrieve a valid cached research response."""

        response = self.repository.get(
            cache_key
        )

        if response is not None:

            logger.info(
                "Research cache hit: %s",
                cache_key[:12]
            )

        else:

            logger.info(
                "Research cache miss: %s",
                cache_key[:12]
            )

        return response

    # ==========================================
    # Store Research Response
    # ==========================================

    def cache_response(
        self,
        cache_key: str,
        response: ResearchResponse
    ) -> bool:
        """Store originals only, with a shorter lifetime for limited evidence."""
        if not response.is_cacheable():
            return False

        ttl = get_cache_ttl(response.mode)
        if response.status == "partial":
            ttl = min(ttl, settings.PARTIAL_CACHE_TTL)

        stored = self.repository.set(
            cache_key=cache_key,
            research_id=response.research_id,
            ttl_seconds=ttl
        )

        if stored:

            logger.info(
                "Research response cached | ID: %s | TTL: %ss",
                response.research_id,
                ttl
            )

        return stored

    # ==========================================
    # Workspace Cache Invalidation
    # ==========================================

    def invalidate_workspace(
        self,
        workspace_id: str
    ) -> int:
        """Invalidate cached results for a workspace."""

        deleted = (
            self.repository.invalidate_workspace(
                workspace_id
            )
        )

        logger.info(
            "Workspace cache invalidated | ID: %s | Entries: %s",
            workspace_id,
            deleted
        )

        return deleted

    # ==========================================
    # Expired Cache Cleanup
    # ==========================================

    def cleanup_expired(self) -> int:
        """Remove expired cached research responses."""

        deleted = (
            self.repository.cleanup_expired()
        )

        logger.info(
            "Expired cache entries removed: %s",
            deleted
        )

        return deleted

    # ==========================================
    # Cache Statistics
    # ==========================================

    def get_statistics(self) -> dict:
        """Retrieve cache performance statistics."""

        return self.repository.get_statistics()

    # ==========================================
    # Clear Cache
    # ==========================================

    def clear_cache(self) -> int:
        """Remove all cached research responses."""

        deleted = self.repository.clear()

        logger.info(
            "Research cache cleared | Entries: %s",
            deleted
        )

        return deleted
