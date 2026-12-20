"""
This file tests NEXORA persistence, response caching and checkpointing.
It verifies research history, cache invalidation, workspace isolation
and FastAPI integration using temporary SQLite databases.
"""

import asyncio

from uuid import uuid4
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import settings

from app.storage.database import (
    initialize_database,
    database_session
)

from app.storage.research import ResearchRepository
from app.storage.cache import CacheRepository
from app.storage.workspace import WorkspaceRepository

from app.services.cache import (
    ResearchCacheService,
    generate_cache_key
)

from app.graph.checkpoint import (
    get_sync_checkpointer,
    get_async_checkpointer,
    create_thread_config
)

from app.graph.workflow import build_research_graph

from app.services.research import create_initial_state

from app.agents.models import (
    ResearchPlan,
    ResearchTask,
    ResearchEvidence,
    AgentResult,
    ResearchCitation,
    SynthesisResult
)

from app.schemas import (
    CitationResponse,
    ResearchResponse,
    ResearchMetrics,
    WorkspaceCreate
)

from app.api.research import router


# ==========================================
# Test Fixtures
# ==========================================

@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        tmp_path / "test_nexora.db"
    )

    initialize_database()


@pytest.fixture
def repository():

    return ResearchRepository()


@pytest.fixture
def cache():

    return CacheRepository()


@pytest.fixture
def client():

    app = FastAPI()

    app.include_router(router)

    with TestClient(app) as test_client:

        yield test_client


def create_response(
    repository,
    query="Explain Agentic RAG",
    mode="quick",
    workspace_id=None,
    status="completed"
):

    research_id = str(uuid4())

    repository.create(
        research_id=research_id,
        query=query,
        mode=mode,
        workspace_id=workspace_id
    )

    repository.mark_running(research_id)

    response = ResearchResponse(
        research_id=research_id,
        query=query,
        mode=mode,
        workspace_id=workspace_id,
        answer="Agentic RAG combines agents with retrieval [S1].",
        citations=[CitationResponse(citation_id="S1", evidence_id="e1", source_type="web", title="RAG")],
        status=status,
        metrics=ResearchMetrics(
            total_citations=1, execution_time_seconds=1.5
        )
    )

    assert repository.save_response(response)

    return response


# ==========================================
# 1. Database Schema
# ==========================================

def test_database_schema():

    with database_session() as connection:

        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

    tables = {row["name"] for row in rows}

    assert {
        "workspaces",
        "documents",
        "research_runs",
        "research_cache",
        "cache_statistics"
    }.issubset(tables)


# ==========================================
# 2. Research Persistence
# ==========================================

def test_research_persistence(repository):

    response = create_response(repository)

    stored = repository.get_response(
        response.research_id
    )

    assert stored is not None

    assert stored.answer == response.answer

    assert stored.status == "completed"


# ==========================================
# 3. Research State Transitions
# ==========================================

def test_research_state_transitions(repository):

    research_id = str(uuid4())

    repository.create(
        research_id=research_id,
        query="Explain transformers"
    )

    assert repository.get_by_id(
        research_id
    )["status"] == "pending"

    assert repository.mark_running(research_id)

    assert not repository.mark_running(research_id)

    assert repository.mark_failed(
        research_id,
        "Test failure"
    )

    assert repository.get_by_id(
        research_id
    )["status"] == "failed"

    assert not repository.mark_running(research_id)


# ==========================================
# 4. Research History
# ==========================================

def test_research_history(repository):

    create_response(repository, mode="quick")

    create_response(repository, mode="deep")

    assert repository.count_runs() == 2

    assert repository.count_runs(mode="deep") == 1

    records = repository.list_runs(limit=1)

    assert len(records) == 1

    assert records[0]["mode"] == "deep"


# ==========================================
# 5. Deterministic Cache Keys
# ==========================================

def test_deterministic_cache_keys():

    first = generate_cache_key(
        "Explain RAG",
        mode="quick"
    )

    second = generate_cache_key(
        "  Explain RAG  ",
        mode="quick"
    )

    assert first == second

    assert len(first) == 64


# ==========================================
# 6. Research Mode Isolation
# ==========================================

def test_cache_mode_isolation():

    quick = generate_cache_key(
        "Explain RAG",
        mode="quick"
    )

    deep = generate_cache_key(
        "Explain RAG",
        mode="deep"
    )

    assert quick != deep


# ==========================================
# 7. Cache Miss
# ==========================================

def test_cache_miss(cache):

    assert cache.get("missing-key") is None

    statistics = cache.get_statistics()

    assert statistics["total_misses"] == 1


# ==========================================
# 8. Cache Hit
# ==========================================

def test_cache_hit(repository, cache):

    response = create_response(repository)

    key = generate_cache_key(response.query)

    assert cache.set(
        cache_key=key,
        research_id=response.research_id,
        ttl_seconds=1800
    )

    cached = cache.get(key)

    assert cached is not None

    assert cached.answer == response.answer

    assert cache.get_statistics()["total_hits"] == 1


# ==========================================
# 9. Cache Expiration
# ==========================================

def test_cache_expiration(repository, cache):

    response = create_response(repository)

    key = generate_cache_key(response.query)

    assert cache.set(
        key,
        response.research_id,
        1800
    )

    expired_at = (
        datetime.now(timezone.utc)
        - timedelta(seconds=10)
    ).isoformat(timespec="microseconds")

    with database_session() as connection:

        connection.execute(
            """
            UPDATE research_cache
            SET expires_at = ?
            WHERE cache_key = ?
            """,
            (expired_at, key)
        )

    assert cache.get(key) is None

    assert cache.get_statistics()["total_entries"] == 0


# ==========================================
# 10. Failed and Partial Response Protection
# ==========================================

@pytest.mark.parametrize(
    "status",
    ["failed", "partial"]
)
def test_incomplete_responses_not_cached(
    repository,
    cache,
    status
):

    response = create_response(
        repository,
        status=status
    )

    assert not cache.set(
        "test-key",
        response.research_id,
        1800
    )


# ==========================================
# 11. Workspace Isolation
# ==========================================

def test_workspace_cache_isolation():

    workspaces = WorkspaceRepository()

    first = workspaces.create(
        WorkspaceCreate(name="Workspace A")
    )

    second = workspaces.create(
        WorkspaceCreate(name="Workspace B")
    )

    first_key = generate_cache_key(
        "Explain RAG",
        workspace_id=first.id
    )

    second_key = generate_cache_key(
        "Explain RAG",
        workspace_id=second.id
    )

    assert first_key != second_key


# ==========================================
# 12. Document Fingerprint Changes
# ==========================================

def test_document_fingerprint_change():

    workspace = WorkspaceRepository().create(
        WorkspaceCreate(name="Test Workspace")
    )

    before = generate_cache_key(
        "Summarize documents",
        workspace_id=workspace.id
    )

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    with database_session() as connection:

        connection.execute(
            """
            INSERT INTO documents (
                id,
                workspace_id,
                filename,
                file_hash,
                file_path,
                status,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid4()),
                workspace.id,
                "test.pdf",
                "test-hash",
                "test.pdf",
                "completed",
                timestamp,
                timestamp
            )
        )

    after = generate_cache_key(
        "Summarize documents",
        workspace_id=workspace.id
    )

    assert before != after


# ==========================================
# 13. Workspace Cache Invalidation
# ==========================================

def test_workspace_cache_invalidation(
    repository,
    cache
):

    workspace = WorkspaceRepository().create(
        WorkspaceCreate(name="Research Workspace")
    )

    response = create_response(
        repository,
        workspace_id=workspace.id
    )

    key = generate_cache_key(
        response.query,
        workspace_id=workspace.id
    )

    assert cache.set(
        key,
        response.research_id,
        1800
    )

    service = ResearchCacheService()

    assert service.invalidate_workspace(
        workspace.id
    ) == 1

    assert cache.get(key) is None

    assert cache.get_statistics()[
        "total_invalidations"
    ] == 1


# ==========================================
# 14. Workspace Deletion Invalidation
# ==========================================

def test_workspace_deletion(repository, cache):

    workspaces = WorkspaceRepository()

    workspace = workspaces.create(
        WorkspaceCreate(name="Delete Workspace")
    )

    response = create_response(
        repository,
        workspace_id=workspace.id
    )

    key = generate_cache_key(
        response.query,
        workspace_id=workspace.id
    )

    assert cache.set(
        key,
        response.research_id,
        1800
    )

    assert workspaces.delete(workspace.id)

    assert cache.get(key) is None

    # Historical reports must remain available.

    assert repository.get_response(
        response.research_id
    ) is not None


# ==========================================
# 15. Research Deletion Cascade
# ==========================================

def test_research_deletion_cascade(
    repository,
    cache
):

    response = create_response(repository)

    assert cache.set(
        "cascade-key",
        response.research_id,
        1800
    )

    assert repository.delete(
        response.research_id
    )

    assert cache.get("cascade-key") is None


# ==========================================
# 16. Cache Statistics
# ==========================================

def test_cache_statistics(repository, cache):

    response = create_response(repository)

    assert cache.set(
        "statistics-key",
        response.research_id,
        1800
    )

    cache.get("statistics-key")

    cache.get("missing-key")

    statistics = cache.get_statistics()

    assert statistics["total_hits"] == 1

    assert statistics["total_misses"] == 1

    assert statistics["total_writes"] == 1

    assert statistics["hit_rate"] == 50.0


# ==========================================
# Mock External Research Agents
# ==========================================

def mock_research_agents(monkeypatch):

    task = ResearchTask(
        agent="web",
        query="Explain Agentic RAG",
        objective="Collect relevant evidence"
    )

    plan = ResearchPlan(
        objective="Explain Agentic RAG",
        reasoning="Web research is sufficient.",
        tasks=[task]
    )

    evidence = ResearchEvidence(
        source_type="web",
        title="Test Research Source",
        content="Agentic RAG combines agents and retrieval.",
        url="https://example.com"
    )

    result = AgentResult(
        task_id=task.task_id,
        agent="web",
        query=task.query,
        status="completed",
        evidence=[evidence]
    )

    synthesis = SynthesisResult(
        answer="Agentic RAG combines agents and retrieval.",
        status="completed",
        total_evidence=1,
        evidence_used=1
    )

    monkeypatch.setattr(
        "app.graph.nodes.create_research_plan",
        lambda *args, **kwargs: plan
    )

    monkeypatch.setattr(
        "app.graph.nodes.run_web_agent",
        lambda *args, **kwargs: result
    )

    monkeypatch.setattr(
        "app.graph.nodes.synthesize_research",
        lambda *args, **kwargs: synthesis
    )


# ==========================================
# 17. Synchronous Checkpoint Persistence
# ==========================================

def test_sync_checkpoint_persistence(monkeypatch):

    mock_research_agents(monkeypatch)

    state = create_initial_state(
        "Explain Agentic RAG"
    )

    config = create_thread_config(
        state["research_id"]
    )

    with get_sync_checkpointer() as checkpointer:

        graph = build_research_graph(
            checkpointer=checkpointer
        )

        result = graph.invoke(
            state,
            config=config
        )

        assert result["status"] == "completed"

    # Reopen the database using a new connection.

    with get_sync_checkpointer() as checkpointer:

        graph = build_research_graph(
            checkpointer=checkpointer
        )

        snapshot = graph.get_state(config)

        assert snapshot.values["research_id"] == (
            state["research_id"]
        )

        assert snapshot.values["status"] == "completed"

        assert snapshot.values["plan"].tasks

        assert snapshot.values["agent_results"]

        assert isinstance(
            snapshot.values["synthesis"], SynthesisResult
        )

        assert len(
            list(graph.get_state_history(config))
        ) > 1


# ==========================================
# 18. Asynchronous Checkpoint Persistence
# ==========================================

def test_async_checkpoint_persistence(monkeypatch):

    mock_research_agents(monkeypatch)

    async def run():

        state = create_initial_state(
            "Explain Agentic RAG"
        )

        config = create_thread_config(
            state["research_id"]
        )

        async with get_async_checkpointer() as checkpointer:

            graph = build_research_graph(
                checkpointer=checkpointer
            )

            result = await graph.ainvoke(
                state,
                config=config
            )

            assert result["status"] == "completed"

        async with get_async_checkpointer() as checkpointer:

            graph = build_research_graph(
                checkpointer=checkpointer
            )

            snapshot = await graph.aget_state(config)

            assert snapshot.values["status"] == "completed"

            assert isinstance(
                snapshot.values["synthesis"], SynthesisResult
            )

    asyncio.run(run())


# ==========================================
# Mock Research Execution for API Tests
# ==========================================

@pytest.fixture
def mocked_execution(monkeypatch):

    async def fake_execution(
        query,
        mode="quick",
        workspace_id=None,
        research_id=None,
        enable_checkpointing=False
    ):

        assert enable_checkpointing is True

        return {
            "research_id": research_id,
            "query": query,
            "mode": mode,
            "workspace_id": workspace_id,
            "status": "completed",
            "agent_results": [],
            "errors": [],
            "execution_time_seconds": 1.0,
            "synthesis": SynthesisResult(
                answer="Test research response [S1].",
                citations=[ResearchCitation(citation_id="S1", evidence_id="e1", source_type="web", title="RAG")],
                status="completed"
            )
        }

    mock = AsyncMock(
        side_effect=fake_execution
    )

    monkeypatch.setattr(
        "app.services.persistent_research.aexecute_research",
        mock
    )

    return mock


# ==========================================
# 19. Persistent Research API
# ==========================================

def test_persistent_research_api(
    client,
    repository,
    mocked_execution
):

    response = client.post(
        "/research",
        json={
            "query": "Explain Agentic RAG",
            "mode": "quick"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"

    assert data["cache_hit"] is False

    assert repository.get_response(
        data["research_id"]
    ) is not None

    assert mocked_execution.await_count == 1


# ==========================================
# 20. Cache Hit API
# ==========================================

def test_cache_hit_api(
    client,
    mocked_execution
):

    payload = {
        "query": "Explain Agentic RAG",
        "mode": "quick"
    }

    first = client.post("/research", json=payload)

    second = client.post("/research", json=payload)

    assert first.status_code == 200

    assert second.status_code == 200

    original = first.json()

    cached = second.json()

    assert cached["cache_hit"] is True

    assert cached["research_id"] != original["research_id"]

    assert cached["cached_from_research_id"] == (
        original["research_id"]
    )

    assert cached["answer"] == original["answer"]

    assert mocked_execution.await_count == 1


# ==========================================
# 21. Force Refresh
# ==========================================

def test_force_refresh(client, mocked_execution):

    payload = {
        "query": "Explain Agentic RAG",
        "mode": "quick"
    }

    first = client.post("/research", json=payload)

    assert first.status_code == 200

    payload["force_refresh"] = True

    second = client.post("/research", json=payload)

    assert second.status_code == 200

    assert second.json()["cache_hit"] is False

    assert mocked_execution.await_count == 2


# ==========================================
# 22. Research History API
# ==========================================

def test_research_history_api(
    client,
    repository
):

    response = create_response(repository)

    history = client.get("/research/history")

    assert history.status_code == 200

    assert history.json()["total"] == 1

    research_id = response.research_id

    record = client.get(
        f"/research/history/{research_id}"
    )

    assert record.status_code == 200

    stored = client.get(
        f"/research/history/{research_id}/response"
    )

    assert stored.status_code == 200

    assert stored.json()["answer"] == response.answer


# ==========================================
# 23. Cache Management API
# ==========================================

def test_cache_management_api(
    client,
    repository,
    cache
):

    response = create_response(repository)

    assert cache.set(
        "management-key",
        response.research_id,
        1800
    )

    statistics = client.get(
        "/research/cache/stats"
    )

    assert statistics.status_code == 200

    assert statistics.json()["active_entries"] == 1

    cleared = client.delete("/research/cache")

    assert cleared.status_code == 200

    assert cleared.json()["deleted_entries"] == 1

    assert cache.get("management-key") is None


# ==========================================
# 24. Invalid Workspace API
# ==========================================

def test_invalid_workspace_api(
    client,
    mocked_execution
):

    response = client.post(
        "/research",
        json={
            "query": "Explain RAG",
            "workspace_id": "nonexistent-workspace"
        }
    )

    assert response.status_code == 422

    assert mocked_execution.await_count == 0


# ==========================================
# 25. Missing Research Record
# ==========================================

def test_missing_research_record(client):

    response = client.get(
        "/research/history/nonexistent-id"
    )

    assert response.status_code == 404


# ==========================================
# 26. Delete Research History API
# ==========================================

def test_delete_research_history_api(
    client,
    repository
):

    response = create_response(repository)

    research_id = response.research_id

    deleted = client.delete(
        f"/research/history/{research_id}"
    )

    assert deleted.status_code == 200

    assert repository.get_by_id(research_id) is None
