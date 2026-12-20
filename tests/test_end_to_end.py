"""Exercise the backend with local ingestion, retrieval, exports and cleanup."""

import json
from unittest.mock import Mock

import pymupdf
from langchain_core.messages import AIMessageChunk

from app.agents.models import ResearchPlan, ResearchTask
from app.config import settings
from app.storage.database import owner
from app.services.cache import get_workspace_fingerprint


def test_backend_contract(client):
    assert client.get("/health").json()["status"] == "healthy"
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {
        "/health", "/workspaces", "/documents/upload", "/documents/retrieve",
        "/research", "/research/stream", "/research/history", "/research/cache",
        "/reports/{research_id}", "/reports/{research_id}/markdown",
        "/reports/{research_id}/pdf"
    } <= paths.keys()
    for suffix, media in [("", "application/json"), ("/markdown", "text/markdown"),
                          ("/pdf", "application/pdf")]:
        route = paths["/reports/{research_id}" + suffix]["get"]
        assert media in route["responses"]["200"]["content"]
    assert client.get("/workspaces/unknown").status_code == 404
    for path in ("/research", "/research/stream"):
        assert client.post(path, json={"query": "Example", "workspace_id": "unknown"}).status_code == 422


def test_document_to_report(client, monkeypatch, cloud):
    query = "What mechanism do transformers use?"
    workspace = client.post("/workspaces", json={"name": "Research"}).json()["id"]
    empty = get_workspace_fingerprint(workspace)
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_textbox(
            pymupdf.Rect(40, 50, 550, 250),
            "Transformers use self-attention to model relationships between tokens. "
            "Multi-head attention captures different representations in parallel."
        )
        upload = client.post(
            "/documents/upload", files={"file": ("paper.pdf", pdf.tobytes(), "application/pdf")},
            data={"workspace_id": workspace, "enable_ocr": "false", "enable_vision": "false"}
        )
    assert upload.status_code == 201, upload.text
    document = upload.json()["document"]
    assert document["status"] == "completed"
    assert get_workspace_fingerprint(workspace) != empty
    assert client.delete("/workspaces/" + workspace).status_code == 409

    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = ResearchPlan(
        objective=query, reasoning="Consult the uploaded paper.",
        tasks=[ResearchTask(agent="document", query=query, objective="Find the mechanism")]
    )
    model.invoke.return_value = AIMessageChunk(content="Self-attention [S1].")
    model.stream.return_value = [
        AIMessageChunk(content="Self-attention"), AIMessageChunk(content=" [S1].")
    ]
    monkeypatch.setattr("app.agents.supervisor.get_text_llm", lambda: model)
    monkeypatch.setattr("app.agents.synthesizer.get_text_llm", lambda: model)
    request = {"query": query, "workspace_id": workspace}
    first = client.post("/research", json=request).json()
    assert first["status"] == "completed", first
    assert first["citations"][0]["document_id"] == document["id"]
    assert "self-attention" in model.invoke.call_args.args[0][-1].content
    stream = client.post("/research/stream", json={**request, "force_refresh": True})
    assert stream.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]
    assert "agent_completed" in [event["event_type"] for event in events]
    assert sum(event["event_type"] == "answer_chunk" for event in events) == 2
    final = events[-1]["data"]["response"]
    research_id = final["research_id"]
    history = "/research/history/" + research_id
    assert client.get("/research/history").json()["total"] == 2
    assert client.get(history + "/response").json() == final
    report = "/reports/" + research_id
    assert client.get(report).json()["answer"] == final["answer"]
    assert "paper.pdf" in client.get(report + "/markdown").text
    assert client.get(report + "/pdf").content.startswith(b"%PDF-")
    cached = client.post("/research", json=request).json()
    assert cached["cache_hit"] and cached["cached_from_research_id"] == research_id
    model.invoke.assert_called_once()
    model.stream.assert_called_once()
    assert client.delete("/documents/" + document["id"]).status_code == 204
    assert client.get("/documents/" + workspace).json() == []
    assert not cloud.points
    assert not (settings.DOCUMENTS_DIR / owner.get() / document["id"]).exists()
    assert get_workspace_fingerprint(workspace) == empty
    assert client.get("/research/cache/stats").json()["active_entries"] == 0
    assert client.delete(history).status_code == 200
    assert client.get(report).status_code == 404
    assert client.delete("/workspaces/" + workspace).status_code == 204
