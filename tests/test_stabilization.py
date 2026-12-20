"""Offline regressions for cache admission, refresh, math and visual evidence."""

import json
from datetime import datetime
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pymupdf
import pytest
from langchain_core.messages import AIMessageChunk
from PIL import Image
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

from app.agents.models import AgentResult, ResearchEvidence, ResearchPlan, ResearchTask
from app.config import settings
from app.graph import nodes
from app.ingestion.chunking import chunk_document_elements
from app.ingestion.pdf_parser import parse_pdf
from app.services import vision
from app.services.cache import generate_cache_key, get_cache_ttl
from app.storage.database import database_session
from frontend.sse_client import parse_events
from frontend.state import Run, _consume, poll
from shared.markdown_math import math_markdown


def test_configured_ttl_and_model_keys(monkeypatch):
    key = generate_cache_key("Question")
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "changed")
    assert key != generate_cache_key("Question")
    monkeypatch.setattr(settings, "CACHE_TTL", 600)
    assert get_cache_ttl("quick") == 600
    assert get_cache_ttl("deep") == 600


@pytest.fixture
def limited(monkeypatch):
    task = ResearchTask(agent="web", query="Example", objective="Find evidence")
    planner = Mock(return_value=ResearchPlan(objective="Example", reasoning="Test", tasks=[task]))
    result = AgentResult(
        agent="web", query=task.query, task_id=task.task_id, status="completed",
        evidence=[ResearchEvidence(source_type="web", title="Notes", content=f"Fact {i}")
                  for i in range(12)]
    )
    worker = Mock(return_value=result)
    model = Mock()
    model.stream.side_effect = lambda messages: iter([AIMessageChunk(content="Valid [S1]")])
    model.invoke.return_value = AIMessageChunk(content="Valid [S1]")
    monkeypatch.setattr(nodes, "create_research_plan", planner)
    monkeypatch.setattr(nodes, "run_web_agent", worker)
    monkeypatch.setattr("app.agents.synthesizer.get_text_llm", lambda: model)
    return planner, worker, model


def stream(client):
    return list(parse_events(client.post("/research/stream", json={"query": "Example"}).iter_lines()))


@pytest.mark.parametrize("first_stream", [True, False])
def test_only_budget_partial_can_cross_cache_paths(client, limited, first_stream, monkeypatch):
    monkeypatch.setattr(settings, "PARTIAL_CACHE_TTL", 90)
    planner, worker, model = limited
    request = {"query": "Example"}
    if first_stream:
        first = stream(client)[-1]["data"]["response"]
        hit = client.post("/research", json=request).json()
    else:
        first = client.post("/research", json=request).json()
        events = stream(client)
        assert [e["event_type"] for e in events] == ["research_started", "cache_hit", "research_completed"]
        hit = events[-1]["data"]["response"]
    assert first["status"] == hit["status"] == "partial"
    assert hit["cache_hit"] and hit["cached_from_research_id"] == first["research_id"]
    assert hit["limitations"] == first["limitations"] and hit["metrics"]["total_tasks"] == 0
    assert planner.call_count == worker.call_count == model.invoke.call_count + model.stream.call_count == 1
    with database_session() as db:
        created, expires = db.execute("SELECT created_at, expires_at FROM research_cache").fetchone()
        assert (datetime.fromisoformat(expires) - datetime.fromisoformat(created)).total_seconds() == 90
    forced = client.post("/research", json={**request, "force_refresh": True}).json()
    assert not forced["cache_hit"] and worker.call_count == 2
    assert stream(client)[-1]["data"]["response"]["cached_from_research_id"] == forced["research_id"]


@pytest.mark.parametrize("answer", ["Uncited", "Invalid [S1] [S99]", "Invalid 【S1】 【S99】",
                                    "Invalid (S1) and (S99)", None])
def test_degraded_synthesis_not_cached(client, limited, answer):
    planner, worker, model = limited
    if answer is None:
        model.stream.side_effect = RuntimeError("provider unavailable")
    else:
        model.stream.side_effect = lambda messages: iter([AIMessageChunk(content=answer)])
    for _ in range(2):
        result = stream(client)[-1]["data"]["response"]
        assert result["status"] == "partial" and not result["cache_hit"]
    assert planner.call_count == worker.call_count == model.stream.call_count == 2


def test_unicode_citations_require_mapped_prose(client, limited):
    _, _, model = limited
    model.stream.side_effect = lambda messages: iter([
        AIMessageChunk(content="Valid 【S1】 and `【S3】` plus $[S4]$.")
    ])
    first = stream(client)[-1]["data"]["response"]
    assert first["answer"] == "Valid [S1] and `【S3】` plus $[S4]$."
    assert [c["citation_id"] for c in first["citations"]] == ["S1"]
    assert stream(client)[-1]["data"]["cache_hit"]
    model.stream.assert_called_once()


def test_current_request_timing_excludes_ui_poll_delay(monkeypatch):
    run = Run("Example")
    api = Mock()
    api.stream.return_value = iter([
        {"event_type": "cache_hit", "research_id": "new"},
        {"event_type": "research_completed", "research_id": "new", "data": {
            "response": {"research_id": "new", "cache_hit": True, "status": "completed",
                         "answer": "Saved", "metrics": {"execution_time_seconds": 15.0}}
        }}
    ])
    monkeypatch.setattr("frontend.state.perf_counter", Mock(side_effect=[1.0, 1.042]))
    _consume(api, {}, run.events)
    poll({"run": run, "reads": {}})
    assert run.request_seconds == pytest.approx(0.042)
    assert run.result["cache_hit"] and not run.tasks


def test_refresh_metadata_only(monkeypatch):
    calls = []

    def request(method, url, **kwargs):
        if url.endswith("/sessions"):
            return httpx.Response(201, json={"expires_at": 4102444800},
                                  request=httpx.Request(method, url),
                                  headers={"Set-Cookie": "nexora_session=demo"})
        assert method == "GET"
        path = httpx.URL(url).path
        calls.append((path, kwargs.get("params", {}).get("status")))
        payload = {
            "/health": {"status": "healthy"},
            "/research/history": {"total": 0, "records": []},
            "/research/cache/stats": {"total_requests": 0},
            "/workspaces": [{"id": "w", "name": "Lab"}],
            "/documents/w": []
        }
        return httpx.Response(200, json=payload[path])

    monkeypatch.setattr(httpx, "request", request)
    ui = AppTest.from_file("../frontend/streamlit_app.py", default_timeout=15).run()
    ui.run()
    active = Run("Active question")
    ui.session_state["run"] = active
    ui.session_state["workspace"] = "w"
    ui.session_state["selected"] = "saved"
    calls.clear()
    ui.button(key="refresh_data").click().run()
    assert not ui.exception and ui.success[0].value == "Data refreshed."
    assert ui.session_state["run"] is active and active.active
    assert ui.session_state["workspace"] == "w" and ui.session_state["selected"] == "saved"
    assert any("Last refreshed" in caption.value for caption in ui.caption)
    assert {s for path, s in calls if path.endswith("history")} == {
        None, "completed", "partial", "failed", "pending", "running"
    }
    assert {p for p, _ in calls} == {
        "/health", "/research/history", "/research/cache/stats", "/workspaces", "/documents/w"
    }


def test_math_through_stream_history_and_reports(client, limited):
    _, _, model = limited
    fragments = [r"Use \(x < y\) [S1].", "\n\n\\[\\fr", "ac{1}{2} + x^2\\]", "\n\n$\\pi$"]
    model.stream.side_effect = lambda messages: (AIMessageChunk(content=s) for s in fragments)
    run = Run("Example")
    for event in stream(client):
        run.apply(event)
        if event["event_type"] == "answer_chunk" and "frac" in run.answer:
            assert "$$\n" in math_markdown(run.answer, frontend=True)
    answer = "".join(fragments)
    assert run.answer == answer
    history = client.get(f"/research/history/{run.research_id}/response").json()
    path = f"/reports/{run.research_id}"
    assert history["answer"] == client.get(path).json()["answer"] == answer
    markdown = client.get(path + "/markdown").text
    assert "$x < y$ [S1]" in markdown and "$$\n\\frac{1}{2} + x^2\n$$" in markdown
    with pymupdf.open(stream=client.get(path + "/pdf").content, filetype="pdf") as pdf:
        content = "".join(page.get_text() for page in pdf)
        assert "x²" in content and "π" in content and "[S1]" in content and r"\frac" not in content


def test_math_preserves_literals_and_tables():
    literal = "```python\nprint(r'\\(x\\) < y')\n```\n`\\[code\\]`"
    sample = literal + "\n| $x$ | " + r"\\(\\sqrt{a}\\) | [S1] |"
    assert math_markdown(sample, frontend=True) == literal + "\n| $x$ | " + r"$\sqrt{a}$ | [S1] |"
    assert math_markdown(r"Cost $5 to $10. \$3") == r"Cost $5 to $10. \$3"
    assert math_markdown(r"\(\begin{matrix}a\\beta\end{matrix}\)") == r"$\begin{matrix}a\\beta\end{matrix}$"
    assert math_markdown("$\frac{1}{2} + \text{n}$") == r"$\frac{1}{2} + \text{n}$"
    assert math_markdown(r"Start \[\fr", frontend=True, streaming=True) == "Start …"
    assert math_markdown(r"\[incomplete") == r"\[incomplete"


@pytest.fixture
def vision_clients(monkeypatch):
    monkeypatch.setattr(settings, "VISION_PROVIDER", "groq")
    monkeypatch.setattr(settings, "VISION_GEMINI_FALLBACK", False)
    monkeypatch.setattr(settings, "VISION_MIN_INTERVAL", 1)
    monkeypatch.setattr(settings, "VISION_MAX_RETRIES", 2)
    monkeypatch.setattr(settings, "VISION_MAX_WAIT", 10)
    clock = Mock()
    clock.monotonic.return_value = 0
    monkeypatch.setattr(vision, "time", clock)
    monkeypatch.setattr(vision, "_next_request", {})
    groq, gemini = Mock(), Mock()
    monkeypatch.setattr(vision, "get_vision_llm", lambda: groq)
    monkeypatch.setattr(vision, "get_gemini_llm", lambda: gemini)
    return groq, gemini, clock


def rate_limit(seconds):
    error = RuntimeError("limited")
    error.response = httpx.Response(429, headers={"Retry-After": str(seconds)})
    return error


def test_retry_and_shared_cooldown(vision_clients, monkeypatch):
    groq, gemini, clock = vision_clients
    groq.invoke.side_effect = [rate_limit(4), SimpleNamespace(content="Description"), rate_limit(60)]
    assert vision._describe(b"first", "groq") == "Description"
    clock.sleep.assert_called_once_with(4)
    assert vision._describe(b"first", "groq") == "Description"
    with pytest.raises(RuntimeError, match="limited"):
        vision._describe(b"second", "groq")
    with pytest.raises(vision.VisionCooldownError):
        vision._describe(b"third", "groq")
    assert groq.invoke.call_count == 3
    gemini.invoke.assert_not_called()
    monkeypatch.setattr(settings, "VISION_GEMINI_FALLBACK", True)
    gemini.invoke.return_value = SimpleNamespace(content=[{"type": "text", "text": "Alternate"}])
    assert vision._describe(b"third", "groq") == "Alternate"
    assert not vision.get_cache_path(b"third", "groq").exists()
    assert vision.get_cache_path(b"third", "gemini").is_file()
    gemini.invoke.assert_called_once()


def test_vision_retry_bound(vision_clients):
    groq, _, clock = vision_clients
    groq.invoke.side_effect = rate_limit(1)
    with pytest.raises(RuntimeError):
        vision._describe(b"test", "groq")
    assert groq.invoke.call_count == 3 and clock.sleep.call_count == 2


def test_sparse_figure_pages_continue_after_error(tmp_path, monkeypatch):
    path = tmp_path / "test.pdf"
    image = BytesIO()
    Image.new("RGB", (240, 160), "blue").save(image, format="PNG")
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_image((80, 100, 320, 260), stream=image.getvalue())
        page = doc.new_page()
        page.draw_rect((100, 100, 200, 200))
        page.draw_line((200, 150), (300, 150))
        page.draw_rect((300, 100, 400, 200))
        doc.save(path)
    describe = Mock(side_effect=[TimeoutError(), "Test description"])
    monkeypatch.setattr("app.ingestion.pdf_parser.describe_image", describe)
    parsed = parse_pdf(path, "one", "w", path.name, enable_ocr=False)
    assert describe.call_count == 2
    assert parsed.warnings and "TimeoutError" in parsed.warnings[0]
    chunks = chunk_document_elements(parsed.elements)
    assert [(c["page"], c["text"]) for c in chunks] == [(2, "Test description")]
    assert chunks[0]["metadata"]["visual_analyzed"]


def test_visual_routing_and_reuse(monkeypatch):
    from app.services import visual_sources
    from app.agents.synthesizer import build_evidence_context

    task = ResearchTask(agent="document", query="Test", objective="Check")
    plan = ResearchPlan(objective="Demo", tasks=[task], reasoning="Test")
    query = "Explain the diagram on page 2"
    nodes._include_visual_task(plan, {"query": query, "documents_available": True})
    assert plan.tasks[-1].agent == "multimodal"
    row = {"page": 2, "document_id": "d"}
    monkeypatch.setattr(visual_sources, "get_workspace_documents",
                        lambda uid: {"d": {"filename": "document.pdf"}})
    monkeypatch.setattr(visual_sources, "retrieve_hybrid", lambda **kw: [
        {**row, "modality": "text", "text": "Other text"},
        {**row, "modality": "image", "parent_text": "Test diagram description",
         "metadata": {"visual_analyzed": True}}
    ])
    sources = visual_sources.select_visual_sources(query, "w")
    result = nodes.run_multimodal_agent(plan.tasks[-1], sources)
    context, citations = build_evidence_context(result.evidence, "quick")
    assert "Test diagram description" in context and citations["S1"].page == 2


def test_labeled_flowchart_is_not_a_single_row_table(tmp_path, monkeypatch):
    path = tmp_path / "flow.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        for y in (100, 300):
            for x, label in [(42, "Solar panel"), (330, "Battery")]:
                page.draw_rect((x, y, x + 162, y + 81), fill=(0.8, 0.95, 0.9))
                page.insert_text((x + 22, y + 47), label, fontsize=20)
        page.draw_rect((204, 100, 330, 181))  # Real table with a blank middle cell
        page.draw_line((204, 340), (310, 340), width=4)
        page.draw_polyline([(309, 329), (329, 340), (309, 351)], fill=(0, 0, 0))
        doc.save(path)
    describe = Mock(return_value="Solar panel charges the battery.")
    monkeypatch.setattr("app.ingestion.pdf_parser.describe_image", describe)
    parsed = parse_pdf(path, "flow", "ws", path.name)
    tables = [e for e in parsed.elements if e.modality == "table"]
    assert len(tables) == 1 and tables[0].bbox[1] == 100
    assert any(e.modality == "image" and e.metadata["visual_analyzed"] for e in parsed.elements)
    describe.assert_called_once()


def test_table_rules_do_not_mask_separate_diagram():
    from app.ingestion.image_processor import has_vector_graphics

    with pymupdf.open() as doc:
        page = doc.new_page()
        tables = [(40, 40, 240, 180)]
        for x in (40, 140, 240):
            page.draw_line((x, 40), (x, 180))
        for y in (40, 110, 180):
            page.draw_line((40, y), (240, y))
        assert not has_vector_graphics(page, tables)
        page.draw_rect((40, 300, 100, 360))
        page.draw_line((100, 330), (200, 330))
        page.draw_rect((200, 300, 260, 360))
        assert has_vector_graphics(page, tables)


@pytest.mark.parametrize("status, reason", [(429, "rate limit"), (503, "temporarily unavailable")])
def test_free_vision_failure_warning(status, reason):
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(status, request=request, text="private upstream message")
    error = httpx.HTTPStatusError("private request details", request=request, response=response)
    warning = vision.vision_failure_reason(error)
    assert "OpenRouter" in warning and str(status) in warning and reason in warning
    assert "private" not in warning and "https" not in warning


def test_free_vision_fallback_identity_and_limits(vision_clients, monkeypatch):
    groq, gemini, _ = vision_clients
    monkeypatch.setattr(settings, "VISION_OPENROUTER_FALLBACK", True)
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", SecretStr("test"))
    monkeypatch.setattr(settings, "OPENROUTER_VISION_MODEL", "openrouter/free")
    monkeypatch.setattr(settings, "VISION_GEMINI_FALLBACK", True)
    groq.invoke.side_effect = rate_limit(60)
    gemini.invoke.return_value = SimpleNamespace(content="Alternate")
    req = httpx.Request("POST", "https://example.org")
    post = Mock(side_effect=[
        httpx.Response(200, request=req, json={
            "model": "vendor/vision:free", "provider": "Vendor",
            "choices": [{"message": {"content": "Red circle"}}]
        }),
        httpx.Response(429, request=req, headers={"Retry-After": "90"})
    ])
    monkeypatch.setattr(httpx, "post", post)
    assert vision._describe(b"one", "groq") == "Red circle"
    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "openrouter/free"
    assert set(payload["provider"]["max_price"].values()) == {0}
    assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;")
    path = vision.get_cache_path(b"one", "openrouter")
    record = json.loads(path.read_text(encoding="utf8"))
    assert record["model"] == "vendor/vision:free" and record["provider"] == "openrouter"
    assert record["requested_model"] == "openrouter/free" and record["upstream_provider"] == "Vendor"
    assert not vision.get_cache_path(b"one", "groq").exists()
    assert vision._describe(b"two", "groq") == vision._describe(b"three", "groq") == "Alternate"
    assert vision._describe(b"one", "groq") == "Red circle"
    assert groq.invoke.call_count == 1 and post.call_count == 2 and gemini.invoke.call_count == 2
    assert not vision.get_cache_path(b"two", "openrouter").exists()
    monkeypatch.setattr(settings, "OPENROUTER_VISION_MODEL", "vendor/paid")
    assert vision.get_cache_path(b"one", "openrouter") != path
    with pytest.raises(ValueError, match="Only free"):
        vision.OpenRouterVision().invoke([])
    assert post.call_count == 2
