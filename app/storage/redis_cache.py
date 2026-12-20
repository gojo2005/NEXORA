"""Best-effort Upstash/Redis operations with short timeouts and SQLite fallback."""
import json
from contextvars import ContextVar
from functools import lru_cache, wraps
from hashlib import sha256
from time import monotonic

from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from app.config import settings
from app.storage.database import namespace
from app.utils.logger import get_logger

logger = get_logger(__name__)
refresh = ContextVar("refresh", default=False)
_retry_at = 0.0


@lru_cache(maxsize=1)
def client() -> Redis:
    return Redis.from_url(
        settings.REDIS_URL.get_secret_value(), decode_responses=True,
        socket_connect_timeout=1, socket_timeout=1, retry=Retry(NoBackoff(), 0),
    )


def status() -> str:
    if not settings.REDIS_ENABLED:
        return "Disabled"
    return "Unavailable · local fallback" if _retry_at > monotonic() else "Configured"


def execute(method: str, *args, **kwargs):
    global _retry_at
    if not settings.REDIS_ENABLED or _retry_at > monotonic():
        return None
    try:
        return getattr(client(), method)(*args, **kwargs)
    except Exception as exc:
        _retry_at = monotonic() + 30
        logger.warning("Redis unavailable (%s). Using local fallback for 30s.", type(exc).__name__)
        return None


def key(kind: str, identity: str) -> str:
    return f"nexora:{namespace()}:{kind}:{sha256(identity.encode()).hexdigest()}"


def cached_search(func):
    """Cache successful searches only. Force Refresh bypasses lower-level reads."""
    @wraps(func)
    def wrapped(query: str) -> list[dict]:
        if not settings.REDIS_ENABLED:
            return func(query)
        name = key(func.__name__, f"{settings.MAX_SEARCH_RESULTS}:{query}")
        if not refresh.get():
            value = execute("get", name)
            if value:
                try:
                    rows = json.loads(value)
                    if isinstance(rows, list) and all(isinstance(r, dict) for r in rows):
                        return rows
                except ValueError:
                    pass
        rows = func(query)
        if rows and all("error" not in row for row in rows):
            execute("set", name, json.dumps(rows), ex=900)
        return rows
    return wrapped
