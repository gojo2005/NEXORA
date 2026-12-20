"""Offline HTTP, event lifecycle and Streamlit navigation checks."""

from contextlib import contextmanager
from io import BytesIO
import json
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from frontend.api_client import API
from frontend.config import STREAM_TIMEOUT, base_url
from frontend.sse_client import APIError, parse_events
from frontend.state import Run, initialize, poll, submit
from frontend.viewer import citation_data, public_text


URL = "http://127.0.0.1:8000"
REQUEST = {"query": "What is retrieval?", "mode": "deep", "workspace_id": "w", "force_refresh": True}


def event(kind, data=None, **fields):
    return {"event_type": kind, "research_id": "run", "data": data or {}, **fields}


def test_operations(monkeypatch):
    http = Mock(return_value=httpx.Response(200, json={}))
    monkeypatch.setattr(httpx, "request", http)
    client = API(URL + "/")
    client.research(REQUEST)
    assert http.call_args.args == ("POST", URL + "/research")
    assert http.call_args.kwargs["json"] == REQUEST
    client.save_workspace(" Lab ", "Notes")
    assert http.call_args.args == ("POST", URL + "/workspaces")
    assert http.call_args.kwargs["json"] == {"name": "Lab", "description": "Notes"}
    client.save_workspace("Renamed", "", "w")
    assert http.call_args.args == ("PATCH", URL + "/workspaces/w")
    client.workspace("w")
    assert http.call_args.args == ("GET", URL + "/workspaces/w")
    file = BytesIO(b"%PDF-")
    file.name = "paper.pdf"
    client.upload("w", file, True, False)
    assert http.call_args.args == ("POST", URL + "/documents/upload")
    assert http.call_args.kwargs["files"]["file"] == ("paper.pdf", file, "application/pdf")
    assert http.call_args.kwargs["data"] == {
        "workspace_id": "w", "enable_ocr": True, "enable_vision": False
    }
    client.documents("w")
    assert http.call_args.args == ("GET", URL + "/documents/w")
    client.retrieve("w", "query", 6, True, False)
    assert http.call_args.kwargs["json"] == {
        "query": "query", "workspace_id": "w", "top_k": 6,
        "use_reranking": True, "expand_parents": False
    }
    client.delete_document("x")
    assert http.call_args.args == ("DELETE", URL + "/documents/x")
    client.delete_workspace("w")
    assert http.call_args.args == ("DELETE", URL + "/workspaces/w")
    client.history(status="partial", workspace_id=None, offset=10)
    assert http.call_args.kwargs["params"] == {"status": "partial", "offset": 10}
    client.clear("w")
    assert http.call_args.args == ("DELETE", URL + "/research/cache/workspace/w")


@pytest.mark.parametrize("code", [404, 409, 422, 500])
def test_no_replay_or_sensitive_error(monkeypatch, code):
    request = Mock(return_value=httpx.Response(code, json={"detail": "sensitive-token"}))
    monkeypatch.setattr(httpx, "request", request)
    with pytest.raises(APIError) as error:
        API(URL).research(REQUEST)
    request.assert_called_once()
    assert "sensitive" not in str(error.value)


def test_exports(monkeypatch):
    request = Mock(side_effect=[
        httpx.Response(200, content=b"%PDF-1.7"), httpx.Response(200, content=b"# Report"),
        httpx.Response(200, content=b"unexpected")
    ])
    monkeypatch.setattr(httpx, "request", request)
    client = API(URL)
    assert client.download("id", "pdf").startswith(b"%PDF")
    assert request.call_args.args == ("GET", URL + "/reports/id/pdf")
    assert client.download("id", "markdown") == b"# Report"
    assert request.call_args.args == ("GET", URL + "/reports/id/markdown")
    with pytest.raises(APIError):
        client.download("id", "pdf")


def test_sse_boundaries_and_terminal():
    lines = [
        ": heartbeat", "", "data: broken", "", "id: token", "event: answer_chunk",
        'data: {"research_id": "run",', 'data: "data": {"text": "A"}}', "",
        "data: " + json.dumps(event("research_completed")), "", "data: ignored", ""
    ]
    events = list(parse_events(lines))
    assert [item["event_type"] for item in events] == ["malformed", "answer_chunk", "research_completed"]
    assert events[1]["event_id"] == "token" and events[1]["data"]["text"] == "A"


def test_private_blocks_are_excluded():
    assert public_text("<think>private") == ""
    assert public_text("<reasoning>internal</reasoning>Finding [S1]") == "Finding [S1]"
    lines = ["data: " + json.dumps(event("answer_chunk", {"text": {"tool": "internal"}})),
             "", "data: " + json.dumps(event("research_failed")), ""]
    assert list(parse_events(lines))[0] == {"event_type": "malformed"}


def test_post_stream_cleanup(monkeypatch):
    closed = Event()

    @contextmanager
    def stream(method, path, **kwargs):
        assert method == "POST" and path == URL + "/research/stream"
        assert kwargs["json"] == REQUEST and kwargs["timeout"] == STREAM_TIMEOUT
        try:
            yield httpx.Response(
                200, headers={"Content-Type": "text/event-stream; charset=utf-8"},
                text="data: " + json.dumps(event("research_started")) + "\r\n\r\n"
            )
        finally:
            closed.set()

    monkeypatch.setattr(httpx, "stream", stream)
    iterator = API(URL).stream(REQUEST)
    assert next(iterator)["research_id"] == "run" and not closed.is_set()
    with pytest.raises(APIError):
        next(iterator)
    assert closed.is_set()


def test_tasks_and_terminal_replacement():
    run = Run("Question")
    tasks = [{"agent": "web", "task_id": uid} for uid in ("a", "b")]
    run.apply(event("plan_created", {"plan": {"objective": "Find evidence", "tasks": tasks}}))
    for task in tasks:
        run.apply(event("agent_started", **task))
    run.apply(event("agent_failed", **tasks[1]))
    assert run.tasks["a"]["status"] == "running" and run.tasks["b"]["status"] == "failed"
    run.apply(event("agent_completed", {"evidence_count": 3}, **tasks[0]))
    assert run.tasks["a"]["evidence_count"] == 3
    run.apply(event("answer_chunk", {"text": "A ", "reasoning": "private"}))
    assert run.answer == "A "
    for _ in range(2):
        run.apply(event("answer_chunk", {"text": "[S9]"}, event_id="same"))
    assert run.answer == "A [S9]"
    final = {"research_id": "run", "answer": "A [unverified citation]", "status": "partial"}
    run.apply(event("research_completed", {"response": final}))
    run.apply(event("answer_chunk", {"text": "late"}))
    assert run.answer == final["answer"] and not run.active


def test_cache_and_failure():
    run = Run("Question")
    run.apply(event("cache_hit"))
    assert not run.tasks
    final = {"research_id": "run", "answer": "Saved", "status": "completed", "cache_hit": True}
    run.apply(event("research_completed", {"response": final}))
    assert run.result == final
    failed = Run("Question")
    failed.apply(event("research_failed"))
    assert failed.error and not failed.active


def test_session_guard_and_interruption():
    state = {}
    initialize(state)
    finished = Event()

    def interrupted(payload):
        yield event("research_started")
        finished.set()
        raise APIError("Disconnected")

    api = Mock()
    api.stream.side_effect = interrupted
    assert submit(state, api, REQUEST)
    initialize(state)
    assert not submit(state, api, REQUEST)
    assert finished.wait(3)
    run = state["run"]
    deadline = monotonic() + 3
    while run.active and monotonic() < deadline:
        poll(state)
        sleep(0.01)
    assert run.research_id == "run"
    assert run.error and not run.active and run.research_id == "run"
    api.stream.assert_called_once()


@pytest.mark.parametrize("url", ["javascript:alert(1)", "file:///a", "https://u:p@example.org", "data:bad"])
def test_untrusted_citations(url):
    entry = {"title": "<script>", "url": url, "citation_id": "S2", "source_type": "document",
             "filename": "paper.pdf", "page": 0}
    identifier, title, details, link = citation_data(entry)
    assert identifier == "S2" and "paper.pdf" in details and "Page 0" in details
    assert not link
    assert citation_data({**entry, "url": "https://example.org"})[-1] == "https://example.org"
    with pytest.raises(ValueError):
        base_url(url)


def empty_api(method, url, **kwargs):
    if url.endswith("/sessions"):
        assert method == "POST"
        return httpx.Response(201, json={"expires_at": 4102444800},
                              request=httpx.Request(method, url),
                              headers={"Set-Cookie": "nexora_session=demo; HttpOnly; SameSite=Strict"})
    assert method == "GET"
    assert kwargs["headers"]["Cookie"] == "nexora_session=demo"
    if url.endswith("/workspaces"):
        return httpx.Response(200, json=[])
    if url.endswith("/history"):
        return httpx.Response(200, json={"total": 0, "records": []})
    if url.endswith("/stats"):
        return httpx.Response(200, json=dict.fromkeys(
            ["total_requests", "active_entries", "expired_entries", "total_hits",
             "total_misses", "total_writes", "total_invalidations"], 0
        ))
    if url.endswith("/providers"):
        return httpx.Response(200, json={"Groq": "Configured"})
    assert url.endswith("/health")
    return httpx.Response(200, json={"status": "healthy", "environment": "test",
                                     "max_upload_size_mb": 4, "max_pdf_pages": 12})


def test_knowledge_uses_backend_upload_limits(monkeypatch):
    def with_workspace(method, url, **kwargs):
        if url.endswith("/workspaces"):
            return httpx.Response(200, json=[{"id": "w", "name": "Lab", "description": ""}])
        if url.endswith("/documents/w"):
            return httpx.Response(200, json=[])
        return empty_api(method, url, **kwargs)

    monkeypatch.setattr(httpx, "request", with_workspace)
    app = AppTest.from_file("../frontend/streamlit_app.py", default_timeout=12).run()
    app.switch_page("views/knowledge.py").run()
    assert not app.exception
    assert any("4 MiB and 12 pages" in caption.value for caption in app.caption)


def test_empty_navigation(monkeypatch):
    requests = Mock(side_effect=empty_api)
    monkeypatch.setattr(httpx, "request", requests)
    app = AppTest.from_file("../frontend/streamlit_app.py", default_timeout=12).run()
    assert not app.exception and not app.text_input
    assert app.subheader[0].value == "Recent activity"
    assert all(b.label != "Sign out" for b in app.button)
    for page in ("studio", "knowledge", "library", "reports", "settings", "overview"):
        app.switch_page(f"views/{page}.py").run()
        assert not app.exception and not app.error, page
        if page == "studio":
            app.button(key="sample_0").click().run()
            assert "hybrid retrieval" in app.text_area(key="question").value
            assert app.session_state["run"] is None
    assert sum(c.args[0] == "POST" for c in requests.call_args_list) == 1


def test_offline_dashboard(monkeypatch):
    monkeypatch.setattr(httpx, "request", Mock(side_effect=httpx.ConnectError("secret")))
    app = AppTest.from_file("../frontend/streamlit_app.py", default_timeout=12).run()
    assert not app.exception
    assert "Cannot reach" in app.error[0].value and "secret" not in app.error[0].value


def test_expired_session_discards_cached_state(monkeypatch):
    requests = Mock(side_effect=empty_api)
    monkeypatch.setattr(httpx, "request", requests)
    app = AppTest.from_file("../frontend/streamlit_app.py", default_timeout=12).run()
    app.session_state["research_api"].expires_at = 0
    app.session_state["selected"] = "old-record"
    app.session_state["reads"]["private"] = "old-response"
    app.run()
    assert not app.exception
    assert "private" not in app.session_state["reads"]
    assert app.session_state["selected"] is None
    assert sum(c.args[0] == "POST" for c in requests.call_args_list) == 2


def test_expired_write_never_replayed(monkeypatch):
    request = Mock(side_effect=empty_api)
    monkeypatch.setattr(httpx, "request", request)
    api = API(URL)
    api.start_session("192.0.2.1")
    request.side_effect = None
    request.return_value = httpx.Response(401)
    with pytest.raises(APIError, match="expired"):
        api.research(REQUEST)
    assert request.call_count == 2 and api.expires_at == 0
