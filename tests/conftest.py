"""Isolate backend tests from application data and external providers."""

import os
import socket
from secrets import token_urlsafe
from pydantic import SecretStr

import pytest

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
# Local deployment credentials must never become test inputs.
os.environ.update(APP_ENV="testing", GROQ_API_KEY="", GOOGLE_API_KEY="",
                  OPENROUTER_API_KEY="", PINECONE_API_KEY="", REDIS_ENABLED="false", REDIS_URL="")

from fastapi.testclient import TestClient

from app.config import settings
from app.storage.database import initialize_database


@pytest.fixture(autouse=True)
def isolated_backend(tmp_path, monkeypatch):
    from app.rag.vector_store import get_pinecone, initialize_collection

    from app import quotas
    from app.storage.database import owner
    from app.storage import redis_cache, sessions
    monkeypatch.setattr(settings, "REDIS_ENABLED", False)
    monkeypatch.setattr(redis_cache, "_retry_at", 0)
    monkeypatch.setattr(settings, "VISION_OPENROUTER_FALLBACK", False)
    connect = socket.socket.connect

    def offline(sock, address):
        # Windows asyncio builds its wakeup socket pair over loopback.
        if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
            return connect(sock, address)
        pytest.fail("Unexpected network connection in offline backend tests")

    monkeypatch.setattr(socket.socket, "connect", offline)
    for key in ("DOCUMENTS_DIR", "IMAGES_DIR", "TABLES_DIR", "REPORTS_DIR"):
        monkeypatch.setattr(settings, key, tmp_path / key)
    monkeypatch.setattr(settings, "DATABASE_PATH", tmp_path / "nexora.db")
    monkeypatch.setattr(settings, "CHECKPOINT_DB_PATH", tmp_path / "checkpoints.db")
    settings.create_directories()
    sessions.initialize_registry()
    secret, session = sessions.issue(sessions.digest("testclient"), "")
    token = owner.set(session.principal)
    quota_state = quotas.current.set(session)
    initialize_database()
    yield secret
    quotas.current.reset(quota_state)
    owner.reset(token)
    if get_pinecone.cache_info().currsize:
        get_pinecone().close()
    get_pinecone.cache_clear()
    initialize_collection.cache_clear()


@pytest.fixture
def client(isolated_backend):
    from app.main import app

    with TestClient(app, cookies={"nexora_session": isolated_backend}) as test_client:
        yield test_client


@pytest.fixture
def cloud(monkeypatch):
    from cloud_fakes import CloudIndex
    from app.rag import vector_store, reranker
    index = CloudIndex()
    monkeypatch.setattr(vector_store, "initialize_collection", lambda: index)
    monkeypatch.setattr(vector_store, "get_pinecone", lambda: index)
    monkeypatch.setattr(vector_store, "sleep", lambda _: None)
    monkeypatch.setattr(reranker, "get_pinecone", lambda: index)
    monkeypatch.setattr(settings, "RERANK_PROVIDER", "pinecone")
    monkeypatch.setattr(settings, "PINECONE_API_KEY", SecretStr(token_urlsafe()))
    return index


@pytest.fixture
def direct_index(cloud, monkeypatch):
    # Unit tests call the index directly, bypassing DocumentService registration.
    monkeypatch.setattr("app.rag.vector_store.active_documents", lambda workspace: [
        p["document_id"] for p in cloud.points.values() if p["workspace_id"] == workspace
    ])
    return cloud
