"""Fixed UTC windows with atomic admission across all applicable budgets."""
from contextvars import ContextVar
from time import time

from fastapi import HTTPException

from app.config import settings
from app.storage import redis_cache
from app.storage.sessions import Session, registry

current: ContextVar[Session] = ContextVar("anonymous_session")
HOUR, DAY = 3600, 86400

# Each key has a limit, expiry and local high-water mark. On reconnect, carry
# forward requests served during the outage. Never increment only some windows.
_RESERVE = """
local counts = {}
for i,key in ipairs(KEYS) do
    local offset = 3*(i-1)
    counts[i] = math.max(tonumber(redis.call('GET', key) or 0), tonumber(ARGV[offset+3]))
    if counts[i] >= tonumber(ARGV[offset+1]) then return {-i} end
end
for i,key in ipairs(KEYS) do
    counts[i] = counts[i]+1
    redis.call('SET', key, counts[i], 'EX', ARGV[3*(i-1)+2])
end
return counts
"""


def _reserve(windows: list[tuple[str, int, int]]) -> int:
    """Return seconds until the exhausted window resets, or zero on admission."""
    now = int(time())
    keys, args, local, waits = [], [], [], []
    with registry() as db:
        db.execute("BEGIN IMMEDIATE")
        for name, limit, period in windows:
            key = f"nexora:{{public}}:{name}:{now // period}"
            wait = period - now % period
            row = db.execute("SELECT used FROM quotas WHERE name=?", (key,)).fetchone()
            used = row[0] if row else 0
            if used >= limit:
                return wait
            keys.append(key)
            args.extend((limit, wait + 1, used))
            local.append(used + 1)
            waits.append(wait)

        counts = redis_cache.execute("eval", _RESERVE, len(keys), *keys, *args)
        if counts is not None:
            if counts[0] < 0:
                i = -counts[0] - 1
                # Remember remote exhaustion even if Redis becomes unavailable.
                db.execute("INSERT OR REPLACE INTO quotas VALUES (?,?,?)",
                           (keys[i], windows[i][1], now + waits[i]))
                return waits[i]
            local = counts
        db.executemany("INSERT OR REPLACE INTO quotas VALUES (?,?,?)",
                       [(k, n, now + w) for k, n, w in zip(keys, local, waits, strict=True)])
    return 0


def admit_session(peer: str) -> int:
    return _reserve([
        (f"sessions:{peer}", settings.MAX_SESSIONS_PER_HOUR, HOUR),
        ("sessions:global", settings.MAX_SESSIONS_PER_DAY, DAY),
    ])


def charge(kind: str) -> int:
    session = current.get()
    hourly, daily = {
        "quick": (settings.MAX_QUICK_PER_HOUR, settings.MAX_RESEARCH_PER_DAY),
        "deep": (settings.MAX_DEEP_PER_HOUR, settings.MAX_RESEARCH_PER_DAY),
        "uploads": (settings.MAX_UPLOADS_PER_HOUR, settings.MAX_UPLOADS_PER_DAY),
        "retrieval": (settings.MAX_RETRIEVALS_PER_HOUR, settings.MAX_RETRIEVALS_PER_DAY),
        "workspaces": (10, 300),
        "deletions": (10, 100),
    }[kind]
    group = "research" if kind in ("quick", "deep") else kind
    return _reserve([
        (f"{kind}:session:{session.principal}", hourly, HOUR),
        (f"{kind}:visitor:{session.visitor}", hourly, HOUR),
        (f"{kind}:peer:{session.peer}", hourly * settings.SHARED_PEER_MULTIPLIER, HOUR),
        (f"{group}:global", daily, DAY),
    ])


def enforce_research(mode: str) -> None:
    # Charge the validated Pydantic mode, including cache hits and force refresh.
    wait = charge(mode)
    if wait:
        raise HTTPException(429, "Research budget exhausted.", headers={"Retry-After": str(wait)})
