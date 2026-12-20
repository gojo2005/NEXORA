"""Resolve opaque session cookies before parsing private data. Hold capacity through SSE."""
import asyncio
from threading import Lock

from fastapi import APIRouter, Request, Response
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from app import quotas
from app.config import settings
from app.storage import redis_cache, sessions
from app.storage.database import initialize_database, owner

_lock = Lock()
_active: dict[str, int] = {}
router = APIRouter()


@router.post("/sessions", status_code=201, tags=["Sessions"])
def start_session(request: Request, response: Response):
    """Only the server mints the random cookie. No caller-specified owner is accepted."""
    peer = sessions.digest(request.client.host if request.client else "unknown")
    wait = quotas.admit_session(peer)
    if wait:
        return JSONResponse({"detail": "Session creation limit reached."}, 429,
                            headers={"Retry-After": str(wait)})
    secret, session = sessions.issue(peer, request.headers.get("x-nexora-visitor", ""))
    response.set_cookie(sessions.COOKIE, secret, max_age=settings.SESSION_TTL_HOURS * 3600,
                        httponly=True, secure=settings.APP_ENV == "production", samesite="strict")
    return {"expires_at": session.expires}


class SessionAccess:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in {"/", "/health"}:
            return await self.app(scope, receive, send)

        async def private_send(message):
            if message["type"] == "http.response.start":
                message["headers"].append((b"cache-control", b"private, no-store"))
            await send(message)

        async def reject(code, message, retry=None):
            headers = {"Retry-After": str(retry)} if retry else {}
            await JSONResponse({"detail": message}, code, headers=headers)(scope, receive, private_send)

        headers = Headers(scope=scope)
        path = scope["path"].rstrip("/")
        method = scope["method"]
        kind, capacity = "", 0
        if method in {"POST", "PATCH", "PUT"}:
            upload = path == "/documents/upload"
            maximum = (settings.MAX_UPLOAD_SIZE_MB * 1024**2 if upload else 0) + 65536
            length = headers.get("content-length", "")
            if not length.isascii() or not length.isdigit() or len(length) > 12 or "transfer-encoding" in headers:
                return await reject(411, "Content-Length required.")
            if int(length) > maximum:
                return await reject(413, "Request exceeds the configured size limit.")
            if method == "POST" and path == "/sessions":
                return await self.app(scope, receive, private_send)
            if path in {"/research", "/research/stream"}:
                kind, capacity = "research", settings.MAX_CONCURRENT_RESEARCH
            elif upload:
                kind, capacity = "uploads", 1
            elif path == "/documents/retrieve":
                kind, capacity = "retrieval", 2
            elif path == "/workspaces":
                kind, capacity = "workspaces", 2
        elif method == "DELETE" and path.startswith("/documents/"):
            kind, capacity = "deletions", 1

        secret = Request(scope).cookies.get(sessions.COOKIE, "")
        session = await asyncio.to_thread(sessions.acquire, secret)
        if session is None:
            return await reject(401, "Anonymous session expired or unavailable.")

        owner_state = owner.set(session.principal)
        quota_state = quotas.current.set(session)
        refresh_state = redis_cache.refresh.set(False)
        reserved = False
        try:
            if kind:
                with _lock:
                    if _active.get(kind, 0) < capacity:
                        _active[kind] = _active.get(kind, 0) + 1
                        reserved = True
                if not reserved:
                    return await reject(429, "Server at capacity. Try again shortly.", 10)
                if kind != "research":
                    wait = await asyncio.to_thread(quotas.charge, kind)
                    if wait:
                        return await reject(429, "Usage limit reached. Try again later.", wait)
            await asyncio.to_thread(initialize_database)
            await self.app(scope, receive, private_send)
        finally:
            redis_cache.refresh.reset(refresh_state)
            quotas.current.reset(quota_state)
            owner.reset(owner_state)
            sessions.release(session)
            if reserved:
                with _lock:
                    _active[kind] -= 1
