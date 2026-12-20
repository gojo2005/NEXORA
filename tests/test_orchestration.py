"""
This file tests the integrated NEXORA LangGraph workflow.
It verifies dynamic routing, parallel execution, fault isolation,
visual source selection and FastAPI response validation.
"""

import asyncio
import threading

from unittest.mock import patch

import pymupdf
import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.agents.models import (
    ResearchTask,
    ResearchPlan,
    ResearchEvidence,
    AgentResult,
    ResearchCitation,
    SynthesisResult
)

from app.graph.workflow import (
    build_research_graph,
    get_research_graph
)

from app.graph.routing import route_research_tasks

from app.services.research import (
    create_initial_state,
    execute_research,
    aexecute_research
)

from app.services.visual_sources import (
    extract_requested_pages,
    select_visual_sources
)

from app.api.research import (
    router,
    build_research_response
)


# ==========================================
# Shared Test Fixtures
# ==========================================

@pytest.fixture(autouse=True)
def clear_graph_cache():

    get_research_graph.cache_clear()

    yield

    get_research_graph.cache_clear()


def make_task(agent="web", query="Explain Transformers"):

    return ResearchTask(
        agent=agent,
        query=query,
        objective="Collect relevant evidence"
    )


def make_plan(*tasks):

    return ResearchPlan(
        objective="Research Transformer architecture",
        tasks=list(tasks),
        reasoning="Select relevant research workers."
    )


def make_agent_result(task):

    source_types = {
        "web": "web",
        "academic": "arxiv",
        "document": "document",
        "multimodal": "image"
    }

    return AgentResult(
        task_id=task.task_id,
        agent=task.agent,
        query=task.query,
        status="completed",
        evidence=[
            ResearchEvidence(
                source_type=source_types[task.agent],
                title=f"{task.agent} research evidence",
                content="Transformers use attention mechanisms.",
                url="https://example.com/research"
            )
        ],
        execution_time_seconds=0.1
    )


def fake_synthesis(query, agent_results, mode="quick"):

    evidence = [
        item
        for result in agent_results
        for item in result.evidence
    ]

    if not evidence:

        return SynthesisResult(
            answer="Insufficient research evidence.",
            status="failed",
            limitations=["No evidence available."]
        )

    citations = [

        ResearchCitation(
            citation_id=f"S{index}",
            evidence_id=item.evidence_id,
            source_type=item.source_type,
            title=item.title,
            url=item.url
        )

        for index, item in enumerate(
            evidence,
            start=1
        )
    ]

    failed_workers = any(
        result.status != "completed"
        for result in agent_results
    )

    return SynthesisResult(
        answer="Transformers use attention [S1].",
        citations=citations,
        total_evidence=len(evidence),
        evidence_used=len(evidence),
        limitations=(
            ["Some workers failed."]
            if failed_workers
            else []
        ),
        status=(
            "partial"
            if failed_workers
            else "completed"
        )
    )


# ==========================================
# Test 1: Graph Compilation
# ==========================================

def test_graph_compilation():

    graph = build_research_graph()

    assert graph is not None

    assert callable(graph.invoke)

    assert callable(graph.ainvoke)

    expected_nodes = {
        "initialize",
        "supervisor",
        "web",
        "academic",
        "document",
        "multimodal",
        "synthesizer"
    }

    assert expected_nodes.issubset(
        graph.get_graph().nodes.keys()
    )


# ==========================================
# Test 2: Initial State Isolation
# ==========================================

def test_initial_state_isolation():

    first = create_initial_state(
        query="Explain Transformers"
    )

    second = create_initial_state(
        query="Explain RAG"
    )

    assert first["research_id"] != second["research_id"]

    assert first["status"] == "pending"

    assert first["agent_results"] == []

    assert second["agent_results"] == []

    assert first["agent_results"] is not second["agent_results"]

    assert first["errors"] is not second["errors"]


# ==========================================
# Test 3: Dynamic Task Routing
# ==========================================

def test_dynamic_task_routing():

    web_task = make_task("web")

    academic_task = make_task("academic")

    state = create_initial_state(
        query="Explain Transformers",
        mode="deep"
    )

    state["plan"] = make_plan(
        web_task,
        academic_task
    )

    dispatches = route_research_tasks(state)

    assert isinstance(dispatches, list)

    assert len(dispatches) == 2

    assert dispatches[0].node == "web"

    assert dispatches[1].node == "academic"

    assert dispatches[0].arg["task"].task_id == web_task.task_id


# ==========================================
# Test 4: Unavailable Document Routing
# ==========================================

def test_unavailable_document_routing():

    state = create_initial_state(
        query="Explain Transformers"
    )

    state["plan"] = make_plan(
        make_task("web"),
        make_task("document"),
        make_task("multimodal")
    )

    state["documents_available"] = False

    dispatches = route_research_tasks(state)

    assert isinstance(dispatches, list)

    assert len(dispatches) == 1

    assert dispatches[0].node == "web"


# ==========================================
# Test 5: Complete Graph Execution
# ==========================================

def test_complete_graph_execution():

    web_task = make_task("web")

    academic_task = make_task("academic")

    plan = make_plan(
        web_task,
        academic_task
    )

    with (
        patch(
            "app.graph.nodes.create_research_plan",
            return_value=plan
        ),
        patch(
            "app.graph.nodes.run_web_agent",
            side_effect=make_agent_result
        ) as web_mock,
        patch(
            "app.graph.nodes.run_academic_agent",
            side_effect=make_agent_result
        ) as academic_mock,
        patch(
            "app.graph.nodes.run_document_agent"
        ) as document_mock,
        patch(
            "app.graph.nodes.run_multimodal_agent"
        ) as multimodal_mock,
        patch(
            "app.graph.nodes.synthesize_research",
            side_effect=fake_synthesis
        ) as synthesis_mock
    ):

        result = execute_research(
            query="Explain Transformers",
            mode="deep"
        )

    assert result["status"] == "completed", result.get("errors")

    assert len(result["agent_results"]) == 2

    assert len(result["synthesis"].citations) == 2

    assert result["execution_time_seconds"] >= 0

    web_mock.assert_called_once()

    academic_mock.assert_called_once()

    document_mock.assert_not_called()

    multimodal_mock.assert_not_called()

    synthesis_mock.assert_called_once()

    synthesis_results = (
        synthesis_mock.call_args.kwargs["agent_results"]
    )

    assert len(synthesis_results) == 2


# ==========================================
# Test 6: Repeated Worker Execution
# ==========================================

def test_repeated_worker_execution():

    first_task = make_task(
        "web",
        "Transformer architecture"
    )

    second_task = make_task(
        "web",
        "Transformer applications"
    )

    with (
        patch(
            "app.graph.nodes.create_research_plan",
            return_value=make_plan(
                first_task,
                second_task
            )
        ),
        patch(
            "app.graph.nodes.run_web_agent",
            side_effect=make_agent_result
        ) as web_mock,
        patch(
            "app.graph.nodes.synthesize_research",
            side_effect=fake_synthesis
        ) as synthesis_mock
    ):

        result = execute_research(
            query="Research Transformers",
            mode="deep"
        )

    assert result["status"] == "completed", result.get("errors")

    assert web_mock.call_count == 2

    assert len(result["agent_results"]) == 2

    assert {
        item.task_id
        for item in result["agent_results"]
    } == {
        first_task.task_id,
        second_task.task_id
    }

    synthesis_mock.assert_called_once()


# ==========================================
# Test 7: Parallel Worker Execution
# ==========================================

def test_parallel_worker_execution():

    barrier = threading.Barrier(2)

    def parallel_worker(task):

        # Both workers must reach this barrier.
        # Sequential execution would fail this test.

        barrier.wait(timeout=10)

        return make_agent_result(task)

    plan = make_plan(
        make_task("web"),
        make_task("academic")
    )

    with (
        patch(
            "app.graph.nodes.create_research_plan",
            return_value=plan
        ),
        patch(
            "app.graph.nodes.run_web_agent",
            side_effect=parallel_worker
        ),
        patch(
            "app.graph.nodes.run_academic_agent",
            side_effect=parallel_worker
        ),
        patch(
            "app.graph.nodes.synthesize_research",
            side_effect=fake_synthesis
        )
    ):

        result = execute_research(
            query="Research Transformers",
            mode="deep"
        )

    assert result["status"] == "completed", result.get("errors")

    assert len(result["agent_results"]) == 2

    assert all(
        item.status == "completed"
        for item in result["agent_results"]
    )


# ==========================================
# Test 8: Worker Fault Isolation
# ==========================================

def test_worker_fault_isolation():

    plan = make_plan(
        make_task("web"),
        make_task("academic")
    )

    with (
        patch(
            "app.graph.nodes.create_research_plan",
            return_value=plan
        ),
        patch(
            "app.graph.nodes.run_web_agent",
            side_effect=make_agent_result
        ),
        patch(
            "app.graph.nodes.run_academic_agent",
            side_effect=RuntimeError(
                "Simulated arXiv failure"
            )
        ),
        patch(
            "app.graph.nodes.synthesize_research",
            side_effect=fake_synthesis
        )
    ):

        result = execute_research(
            query="Research Transformers",
            mode="deep"
        )

    assert result["status"] == "partial"

    assert len(result["agent_results"]) == 2

    statuses = {
        item.agent: item.status
        for item in result["agent_results"]
    }

    assert statuses["web"] == "completed"

    assert statuses["academic"] == "failed"

    assert result["synthesis"].citations


# ==========================================
# Test 9: Supervisor Fallback
# ==========================================

def test_supervisor_fallback():

    with (
        patch(
            "app.graph.nodes.create_research_plan",
            side_effect=RuntimeError(
                "Supervisor unavailable"
            )
        ),
        patch(
            "app.graph.nodes.run_web_agent",
            side_effect=make_agent_result
        ),
        patch(
            "app.graph.nodes.synthesize_research",
            side_effect=fake_synthesis
        )
    ):

        result = execute_research(
            query="Explain Transformers",
            mode="quick"
        )

    assert result["status"] == "partial"

    assert len(result["plan"].tasks) == 1

    assert result["plan"].tasks[0].agent == "web"

    assert result["errors"]

    assert result["synthesis"].citations


# ==========================================
# Test 10: Invalid Workspace
# ==========================================

def test_invalid_workspace():

    with (
        patch(
            "app.graph.nodes.database_session"
        ) as database_mock,
        patch(
            "app.graph.nodes.create_research_plan"
        ) as supervisor_mock,
        patch(
            "app.graph.nodes.synthesize_research",
            side_effect=fake_synthesis
        )
    ):

        connection = (
            database_mock.return_value
            .__enter__.return_value
        )

        connection.execute.return_value.fetchone.return_value = None

        result = execute_research(
            query="Summarize my document",
            workspace_id="invalid-workspace-id"
        )

    assert result["status"] == "failed"

    assert result["errors"]

    assert result["agent_results"] == []

    supervisor_mock.assert_not_called()


# ==========================================
# Test 11: Empty Research Plan
# ==========================================

def test_empty_research_plan():

    with (
        patch(
            "app.graph.nodes.create_research_plan",
            return_value=make_plan()
        ),
        patch(
            "app.graph.nodes.run_web_agent"
        ) as web_mock,
        patch(
            "app.graph.nodes.synthesize_research",
            side_effect=fake_synthesis
        )
    ):

        result = execute_research(
            query="Explain Transformers"
        )

    assert result["status"] == "failed"

    assert result["agent_results"] == []

    assert result["synthesis"].limitations

    web_mock.assert_not_called()


# ==========================================
# Test 12: Visual Source Selection
# ==========================================

def test_visual_source_selection(tmp_path):

    pdf_path = tmp_path / "original.pdf"

    with pymupdf.open() as document:

        for index in range(3):

            page = document.new_page()

            page.insert_text(
                (50, 50),
                f"Transformer architecture page {index + 1}"
            )

        document.save(str(pdf_path))

    documents = {
        "document-1": {
            "document_id": "document-1",
            "filename": "transformers.pdf",
            "file_path": str(pdf_path)
        }
    }

    retrieval_results = [
        {
            "document_id": "document-1",
            "page": 2,
            "modality": "image"
        },
        {
            "document_id": "another-workspace-document",
            "page": 1,
            "modality": "image"
        }
    ]

    with (
        patch(
            "app.services.visual_sources.get_workspace_documents",
            return_value=documents
        ),
        patch(
            "app.services.visual_sources.retrieve_hybrid",
            return_value=retrieval_results
        )
    ):

        sources = select_visual_sources(
            query="Explain the diagram on page 2",
            workspace_id="workspace-1"
        )

    assert extract_requested_pages(
        "Explain the diagram on page 2"
    ) == [2]

    assert len(sources) == 1

    assert sources[0]["document_id"] == "document-1"

    assert sources[0]["page"] == 2

    from pathlib import Path

    assert Path(sources[0]["image_path"]).is_file()


# ==========================================
# Test 13: Asynchronous Graph Execution
# ==========================================

def test_async_graph_execution():

    plan = make_plan(
        make_task("web")
    )

    with (
        patch(
            "app.graph.nodes.create_research_plan",
            return_value=plan
        ),
        patch(
            "app.graph.nodes.run_web_agent",
            side_effect=make_agent_result
        ),
        patch(
            "app.graph.nodes.synthesize_research",
            side_effect=fake_synthesis
        )
    ):

        result = asyncio.run(
            aexecute_research(
                query="Explain Transformers"
            )
        )

    assert result["status"] == "completed", result.get("errors")

    assert len(result["agent_results"]) == 1

    assert result["synthesis"].citations


# ==========================================
# Test 14: Research Response Conversion
# ==========================================

def test_research_response_conversion():

    task = make_task("web")

    agent_result = make_agent_result(task)

    state = create_initial_state(
        query="Explain Transformers"
    )

    state["plan"] = make_plan(task)

    state["agent_results"] = [agent_result]

    state["synthesis"] = fake_synthesis(
        query=state["query"],
        agent_results=[agent_result]
    )

    state["execution_time_seconds"] = 1.5

    response = build_research_response(state)

    assert response.status == "completed"

    assert response.research_id == state["research_id"]

    assert response.agents_used == ["web"]

    assert len(response.citations) == 1

    assert response.metrics.total_tasks == 1

    assert response.metrics.completed_tasks == 1

    assert response.metrics.total_citations == 1

    assert response.metrics.execution_time_seconds == 1.5


# ==========================================
# Test 15: FastAPI Research Endpoint
# ==========================================

def test_fastapi_research_endpoint():

    test_app = FastAPI()

    test_app.include_router(router)

    client = TestClient(test_app)

    plan = make_plan(
        make_task("web")
    )

    with (
        patch(
            "app.graph.nodes.create_research_plan",
            return_value=plan
        ),
        patch(
            "app.graph.nodes.run_web_agent",
            side_effect=make_agent_result
        ),
        patch(
            "app.graph.nodes.synthesize_research",
            side_effect=fake_synthesis
        )
    ):

        response = client.post(
            "/research",
            json={
                "query": "Explain Transformers",
                "mode": "quick",
                "workspace_id": None
            }
        )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed", data

    assert data["research_id"]

    assert data["answer"]

    assert len(data["citations"]) == 1

    assert data["agents_used"] == ["web"]

    assert data["metrics"]["completed_tasks"] == 1


# ==========================================
# Test 16: Invalid API Request
# ==========================================

def test_invalid_api_request():

    test_app = FastAPI()

    test_app.include_router(router)

    client = TestClient(test_app)

    response = client.post(
        "/research",
        json={
            "query": "   ",
            "mode": "quick"
        }
    )

    assert response.status_code == 422

    response = client.post(
        "/research",
        json={
            "query": "Explain Transformers",
            "mode": "invalid-mode"
        }
    )

    assert response.status_code == 422
