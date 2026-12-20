"""Offline tests for public access, overlapping budgets and expired resources."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from secrets import token_urlsafe
from unittest.mock import Mock

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import quotas
from app.config import settings
from app.main import app
from app.rag import vector_store
from app.storage import redis_cache, sessions
from app.storage.database import initialize_database, owner, scoped_path
from frontend.api_client import API

REQUEST = {"query": "A research question", "workspace_id": "missing"}


def test_missing_owner_cannot_open_shared_storage():
    with pytest.raises(LookupError):
        Context().run(scoped_path, settings.DATABASE_PATH)


def visitor(hint=""):
    client = TestClient(app)
    response = client.post("/sessions", headers={"X-Nexora-Visitor": hint})
    assert response.status_code == 201
    assert list(response.json()) == ["expires_at"]
    assert "httponly" in response.headers["set-cookie"].lower()
    assert "samesite=strict" in response.headers["set-cookie"].lower()
    assert "no-store" in response.headers["cache-control"]
    return client


def test_server_issues_unpredictable_session_and_ignores_owner_claims(client):
    other = visitor()
    assert client.cookies[sessions.COOKIE] != other.cookies[sessions.COOKIE]
    forged = TestClient(app)
    headers = {"X-Owner": owner.get(), "Cookie": f"{sessions.COOKIE}={token_urlsafe(32)}"}
    assert forged.get("/workspaces", headers=headers).status_code == 401
    response = forged.post("/sessions", json={"owner": owner.get()})
    assert response.status_code == 201
    assert sessions.digest(forged.cookies[sessions.COOKIE]) != owner.get().removeprefix("anon-")
    assert forged.get("/workspaces").json() == []


def test_production_secure_cookie(monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", "production")
    client = TestClient(app, base_url="https://example.test")
    result = client.post("/sessions")
    assert "secure" in result.headers["set-cookie"].lower()
    assert client.get("/workspaces").status_code == 200


def test_streamlit_http_client_keeps_issued_cookie_per_instance(monkeypatch):
    # Fresh HTTP client for each request, just like httpx.request in Streamlit.
    def send(method, url, **kwargs):
        kwargs.pop("trust_env")
        kwargs.pop("timeout")
        return TestClient(app).request(method, url, **kwargs)

    monkeypatch.setattr(httpx, "request", send)
    first, second = API("http://localhost:8000"), API("http://localhost:8000")
    first.start_session("192.0.2.10")
    second.start_session("192.0.2.10")
    first.save_workspace("Visitor one", "")
    assert first.workspaces()[0]["name"] == "Visitor one"
    assert second.workspaces() == []


def test_sessions_do_not_share_remote_namespaces(client):
    name = vector_store.scope("same-id")[0]
    cache_key = redis_cache.key("search", "same question")
    second = visitor()
    session = sessions.acquire(second.cookies[sessions.COOKIE])
    token = owner.set(session.principal)
    try:
        initialize_database()
        assert vector_store.scope("same-id")[0] != name
        assert redis_cache.key("search", "same question") != cache_key
    finally:
        owner.reset(token)
        sessions.release(session)


def test_repeated_sessions_and_forwarded_headers_cannot_reset_mode_budgets(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_QUICK_PER_HOUR", 1)
    monkeypatch.setattr(settings, "MAX_DEEP_PER_HOUR", 1)
    assert client.post("/research", json=REQUEST).status_code == 422
    other = visitor()
    fake_headers = {"X-Forwarded-For": "203.0.113.7", "X-Real-IP": "203.0.113.8"}
    assert other.post("/research/stream", json={**REQUEST, "force_refresh": True},
                      headers=fake_headers).status_code == 429
    deep = {**REQUEST, "mode": "deep"}
    assert other.post("/research/stream", json=deep).status_code == 422
    assert client.post("/research", json=deep).status_code == 429


def test_shared_peer_cap_survives_rotating_hints(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_QUICK_PER_HOUR", 1)
    monkeypatch.setattr(settings, "SHARED_PEER_MULTIPLIER", 2)
    for index, status in enumerate([422, 422, 429]):
        other = visitor(sessions.digest(str(index)))
        assert other.post("/research", json=REQUEST).status_code == status


def test_global_budget_spans_modes_and_sessions(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_RESEARCH_PER_DAY", 1)
    assert client.post("/research", json=REQUEST).status_code == 422
    other = visitor(sessions.digest("second"))
    denied = other.post("/research/stream", json={**REQUEST, "mode": "deep"})
    assert denied.status_code == 429 and int(denied.headers["retry-after"]) > 0


def test_atomic_daily_budget(monkeypatch):
    monkeypatch.setattr(settings, "MAX_RESEARCH_PER_DAY", 1)
    session = quotas.current.get()

    def reserve(_):
        quotas.current.set(session)
        return quotas.charge("quick")

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(reserve, range(4))).count(0) == 1


def test_session_creation_throttle(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_SESSIONS_PER_HOUR", 1)
    visitor()
    response = TestClient(app).post("/sessions", headers={"X-Forwarded-For": "192.0.2.2"})
    assert response.status_code == 429 and "set-cookie" not in response.headers


def test_global_upload_and_retrieval_limits(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOADS_PER_DAY", 1)
    monkeypatch.setattr(settings, "MAX_RETRIEVALS_PER_DAY", 1)
    other = visitor(sessions.digest("new"))
    for actor, code in ((client, 404), (other, 429)):
        assert actor.post("/documents/retrieve", json=REQUEST).status_code == code
        assert actor.post("/documents/upload", data={"workspace_id": "missing"},
                          files={"file": ("missing.pdf", b"bad")}).status_code == code


def test_remote_quota_and_outage_preserve_local_denials(client, monkeypatch):
    fake = Mock()
    fake.eval.side_effect = [[-4], TimeoutError()]
    monkeypatch.setattr(settings, "REDIS_ENABLED", True)
    monkeypatch.setattr(redis_cache, "client", lambda: fake)
    assert client.post("/research", json=REQUEST).status_code == 429
    # A separate operation triggers the Redis circuit breaker.
    assert client.post("/documents/retrieve", json=REQUEST).status_code == 404
    assert "Unavailable" in redis_cache.status()
    assert client.post("/research/stream", json={**REQUEST, "mode": "deep"}).status_code == 429
    assert fake.eval.call_count == 2


def test_expiry_removes_only_inactive_session_and_retries_namespace(client, cloud, monkeypatch):
    uid = client.post("/workspaces", json={"name": "Temporary"}).json()["id"]
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((25, 40), "Short-lived document")
        result = client.post("/documents/upload", data={"workspace_id": uid},
                             files={"file": ("paper.pdf", pdf.tobytes())})
    assert result.status_code == 201 and cloud.points
    other = visitor()
    assert other.post("/workspaces", json={"name": "Keep"}).status_code == 201
    session = sessions.acquire(client.cookies[sessions.COOKIE])
    path = scoped_path(settings.DATABASE_PATH)
    files = settings.DOCUMENTS_DIR / session.principal
    with sessions.registry() as db:
        db.execute("UPDATE sessions SET expires=0 WHERE principal=?", (session.principal,))
    assert client.get("/workspaces").status_code == 401
    sessions.sweep()
    assert path.exists() and files.exists() and cloud.points
    sessions.release(session)
    delete = cloud.delete
    monkeypatch.setattr(cloud, "delete", Mock(side_effect=TimeoutError()))
    sessions.sweep()
    assert not path.exists() and not files.exists() and cloud.points
    with sessions.registry() as db:
        assert db.execute("SELECT retry_at FROM vector_cleanup").fetchone()[0] > 0
        db.execute("UPDATE vector_cleanup SET retry_at=0")
    monkeypatch.setattr(cloud, "delete", delete)
    sessions.sweep()
    assert not cloud.points and other.get("/workspaces").json()[0]["name"] == "Keep"
    assert client.get("/research/history").status_code == 401
