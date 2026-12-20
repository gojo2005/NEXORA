"""Offline contracts for cloud services, quotas, ownership and graceful fallback."""
from types import SimpleNamespace
from unittest.mock import Mock

import pymupdf
import pytest
from pydantic import SecretStr

from app import security
from app.config import settings
from app.rag import vector_store
from app.rag.reranker import rerank_documents
from app.services import vision
from app.services.cache import ResearchCacheService, generate_cache_key
from app.storage import redis_cache
from app.storage.database import initialize_database, namespace
from app.storage.research import ResearchRepository
from test_persistence import create_response


@pytest.fixture
def redis(monkeypatch):
    entries = {}
    fake = Mock()
    fake.get.side_effect = entries.get
    fake.set.side_effect = lambda k, v, ex: entries.update({k: v})

    def reserve(script, n, *args):
        return [args[n + i * 3 + 2] + 1 for i in range(n)]

    fake.eval.side_effect = reserve
    monkeypatch.setattr(redis_cache, "client", lambda: fake)
    monkeypatch.setattr(settings, "REDIS_ENABLED", True)
    return fake


def test_redis_admission_and_stale_entries(redis):
    service = ResearchCacheService()
    response = create_response(ResearchRepository())
    key = generate_cache_key(response.query)
    assert service.cache_response(key, response)
    assert redis.set.call_args.kwargs["ex"] == 3600
    assert service.get_cached_response(key) == response
    response.status = "failed"
    assert not service.cache_response(key, response)
    assert redis.set.call_count == 1
    redis.get.side_effect = ConnectionError("offline")
    assert service.get_cached_response(key)
    assert "Unavailable" in redis_cache.status()
    assert service.clear_cache() == 1
    redis_cache._retry_at = 0
    redis.get.side_effect = None
    redis.get.return_value = redis.set.call_args.args[1]
    assert service.get_cached_response(key) is None


def test_search_cache_and_force_refresh(redis):
    provider = Mock(return_value=[{"title": "Solar energy"}])

    @redis_cache.cached_search
    def search(query):
        return provider(query)

    assert search("solar") == search("solar")
    provider.assert_called_once()
    token = redis_cache.refresh.set(True)
    try:
        search("solar")
        assert provider.call_count == 2
    finally:
        redis_cache.refresh.reset(token)


def test_anonymous_resources(client, redis, cloud):
    from fastapi.testclient import TestClient
    from app.main import app

    visitor = TestClient(app)
    for path in ["/workspaces", "/providers", "/research/history", "/research/cache/stats", "/reports/run"]:
        assert visitor.get(path).status_code == 401
    assert visitor.post("/sessions").status_code == 201
    other = {"Cookie": "nexora_session=" + visitor.cookies["nexora_session"]}
    uid = client.post("/workspaces", json={"name": "Private"}).json()["id"]
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((25, 40), "Restricted content")
        upload = client.post("/documents/upload", data={"workspace_id": uid},
                             files={"file": ("doc.pdf", pdf.tobytes())}).json()
    doc = upload["document"]["id"]
    saved = create_response(ResearchRepository(), workspace_id=uid)
    cache = ResearchCacheService()
    assert cache.cache_response(generate_cache_key(saved.query, workspace_id=uid), saved)
    assert client.get("/workspaces", headers=other).json() == []
    assert client.get("/research/history", headers=other).json()["total"] == 0
    for path in ["/workspaces/" + uid, "/documents/" + uid, "/research/history/" + saved.research_id,
                 "/reports/" + saved.research_id + "/pdf", "/reports/" + saved.research_id + "/markdown"]:
        assert client.get(path, headers=other).status_code == 404
    assert client.delete("/documents/" + doc, headers=other).status_code == 404
    assert visitor.patch("/workspaces/" + uid, json={"name": "Other"}).status_code == 404
    assert visitor.delete("/workspaces/" + uid).status_code == 404
    assert visitor.delete("/research/history/" + saved.research_id).status_code == 404
    assert client.get("/reports/" + saved.research_id + "/markdown").status_code == 200
    assert client.delete("/research/cache", headers=other).json()["deleted_entries"] == 0
    assert client.get("/research/cache/stats").json()["active_entries"] == 1
    body = {"workspace_id": uid, "query": "Read this document"}
    assert client.post("/research/stream", headers=other, json=body).status_code == 422
    assert client.post("/documents/retrieve", headers=other, json=body).status_code == 404
    for _ in range(2):
        assert client.post("/documents/retrieve", json=body).json()["results"]
    assert cloud.queries == ["dense", "bm25"]
    assert client.delete("/documents/" + doc).status_code == 204
    assert client.get("/research/cache/stats").json()["active_entries"] == 0
    assert client.post("/documents/retrieve", json=body).json()["results"] == []


def test_new_database_cannot_match_old_vectors(tmp_path, monkeypatch, direct_index):
    vector_store.add_documents([{"text": "Private", "document_id": "same-id"}], "same")
    assert vector_store.search_vectors("private", "same")
    old = namespace()
    monkeypatch.setattr(settings, "DATABASE_PATH", tmp_path / "fresh.db")
    initialize_database()
    assert old != namespace()
    assert not vector_store.search_vectors("private", "same")


def test_quota_and_capacity(client, redis, monkeypatch):
    monkeypatch.setattr(settings, "MAX_QUICK_PER_HOUR", 1)
    body = {"workspace_id": "missing", "query": "Test limits"}
    assert client.post("/research", json=body).status_code == 422
    redis.eval.assert_called_once()
    redis.eval.side_effect = TimeoutError()
    assert client.post("/research/stream", json=body).status_code == 429
    monkeypatch.setitem(security._active, "research", settings.MAX_CONCURRENT_RESEARCH)
    assert client.post("/research", json=body).headers["retry-after"] == "10"


def test_pdf_validation(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOADS_PER_HOUR", 3)
    uid = client.post("/workspaces", json={"name": "Validation"}).json()["id"]

    def upload(data):
        return client.post("/documents/upload", data={"workspace_id": uid},
                           files={"file": ("bad.pdf", data)})

    assert upload(b"invalid").status_code == 400
    assert upload(b"%PDF-broken").status_code == 400
    with pymupdf.open() as pdf:
        for _ in range(31):
            pdf.new_page()
        assert upload(pdf.tobytes()).status_code == 400
    assert client.get("/documents/" + uid).json() == []


def test_shared_vision_limit_and_redis(monkeypatch, redis):
    monkeypatch.setattr(settings, "MAX_VISION_CALLS", 2)
    monkeypatch.setattr(settings, "VISION_MIN_INTERVAL", 0)
    monkeypatch.setattr(settings, "VISION_GEMINI_FALLBACK", True)
    monkeypatch.setattr(vision, "_next_request", {})
    groq, gemini = Mock(), Mock()
    groq.invoke.side_effect = TimeoutError()
    gemini.invoke.return_value = SimpleNamespace(content="Page scan")
    monkeypatch.setattr(vision, "get_vision_llm", lambda: groq)
    monkeypatch.setattr(vision, "get_gemini_llm", lambda: gemini)
    assert vision._describe(b"page", "groq", "doc", True) == "Page scan"
    assert vision._describe(b"page", "gemini", "doc", True) == "Page scan"
    with pytest.raises(vision.DocumentVisionLimit):
        vision._describe(b"another", "groq", "doc")
    groq.invoke.assert_called_once()
    gemini.invoke.assert_called_once()
    assert "Transcribe" in gemini.invoke.call_args.args[0][0].content[0]["text"]
    assert redis.set.call_args.kwargs["ex"] == 86400


def test_embedding_cache_and_filters(redis, direct_index):
    vector_store.add_documents([{"text": "Energy", "document_id": "d"}], "w")
    for name in ("dense", "bm25"):
        assert vector_store.search_vectors("Energy", "w", using=name)
    assert vector_store.query_vector("Energy")
    assert direct_index.embeds == ["passage", "query"]
    assert direct_index.queries == ["dense", "bm25"]


def test_visibility_timeout(monkeypatch, cloud):
    fetch = Mock(return_value=SimpleNamespace(documents={}))
    monkeypatch.setattr(cloud, "fetch", fetch)
    with pytest.raises(TimeoutError):
        vector_store.add_documents([{"text": "Energy", "document_id": "d"}], "w")
    assert fetch.call_count == 5


def test_rerank_order_and_outage(monkeypatch, cloud):
    provider = Mock(return_value=SimpleNamespace(data=[SimpleNamespace(index=1, score=.92)]))
    monkeypatch.setattr(cloud, "rerank", provider)
    rows = [{"text": "A"}, {"text": "B"}]
    assert rerank_documents("query", rows, 1)[0]["text"] == "B"
    provider.side_effect = TimeoutError()
    first = rerank_documents("query", rows, 1)[0]
    assert first["text"] == "A" and "unavailable" in first["rerank_warning"]
    error = RuntimeError()
    error.status_code = 429
    provider.side_effect = error
    assert "rate limit" in rerank_documents("query", rows, 1)[0]["rerank_warning"]


def test_no_local_model_runtimes():
    from importlib.metadata import distributions
    installed = {d.name.lower().replace("_", "-") for d in distributions()}
    assert not installed.intersection({"torch", "torchvision", "sentence-transformers", "fastembed",
                                       "paddlepaddle", "paddleocr", "onnxruntime", "transformers", "rank-bm25"})


def test_upload_without_index_credentials(client, monkeypatch):
    monkeypatch.setattr(settings, "PINECONE_API_KEY", SecretStr(""))
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 4)
    monkeypatch.setattr(settings, "MAX_PDF_PAGES", 12)
    limits = client.get("/health").json()
    assert (limits["max_upload_size_mb"], limits["max_pdf_pages"]) == (4, 12)
    ingest = Mock()
    monkeypatch.setattr("app.services.document.ingest_pdf", ingest)
    uid = client.post("/workspaces", json={"name": "Offline"}).json()["id"]
    with pymupdf.open() as pdf:
        pdf.new_page()
        result = client.post("/documents/upload", data={"workspace_id": uid},
                             files={"file": ("offline.pdf", pdf.tobytes())})
    assert result.status_code == 503
    ingest.assert_not_called()
    assert not list(settings.DOCUMENTS_DIR.iterdir())
    assert client.get("/documents/" + uid).json() == []


def test_invalid_retrieval_query_is_a_client_error(client):
    response = client.post("/documents/retrieve", json={"query": "   ", "workspace_id": "test"})
    assert response.status_code == 422


def test_research_error_hides_internal_details(client, monkeypatch):
    from unittest.mock import AsyncMock
    from app.api.research import research_service

    monkeypatch.setattr(research_service, "execute", AsyncMock(side_effect=ValueError("private detail")))
    response = client.post("/research", json={"query": "Example query"})
    assert response.status_code == 500
    assert "private detail" not in response.text


