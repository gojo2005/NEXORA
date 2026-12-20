"""Offline web, cache, targeted retrieval and Markdown regressions."""

from datetime import datetime
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessageChunk
from streamlit.testing.v1 import AppTest

from app.agents import web_agent
from app.agents.models import ResearchPlan, ResearchTask
from app.config import settings
from app.graph import nodes
from app.rag import hybrid_retriever
from app.reports.math_text import pdf_math_text
from app.schemas import ResearchResponse
from app.services import visual_sources
from app.storage.database import database_session
from frontend.sse_client import parse_events
from shared.markdown_math import math_markdown


@pytest.fixture
def web(monkeypatch):
    tasks = [ResearchTask(agent="web", query=f"Plants {topic}", objective="Find evidence")
             for topic in ("sunlight", "photosynthesis")]
    planner = Mock(return_value=ResearchPlan(objective="Explain plants", tasks=tasks, reasoning="Test"))
    monkeypatch.setattr(nodes, "create_research_plan", planner)
    primary = Mock()
    primary.invoke.side_effect = lambda params: [
        {"title": params["query"], "content": f"Plants convert sunlight into energy {i}",
         "url": f"https://host{i}.test/{params['query'].split()[-1]}"} for i in range(5)
    ]
    monkeypatch.setattr(web_agent, "search_web", primary)
    request = httpx.Request("GET", "https://en.wikipedia.org/w/api.php")
    wiki = Mock(return_value=httpx.Response(503, request=request))
    monkeypatch.setattr(httpx, "get", wiki)
    model = Mock()
    model.stream.side_effect = lambda messages: iter([AIMessageChunk(content="Plants [S1] [S6]")])
    model.invoke.return_value = AIMessageChunk(content="Plants [S1] [S6]")
    monkeypatch.setattr("app.agents.synthesizer.get_text_llm", lambda: model)
    return planner, primary, wiki, model


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_optional_wiki_warning_and_cache_repeat(client, web, mode, caplog):
    planner, primary, wiki, model = web
    request = {"query": "Explain photosynthesis in plants", "mode": mode}
    events = list(parse_events(client.post("/research/stream", json=request).iter_lines()))
    result = events[-1]["data"]["response"]
    assert result["status"] == "completed" and not result["limitations"]
    unsupported = ResearchResponse.model_validate(result)
    unsupported.citations.clear()
    unsupported.metrics.total_citations = 0
    assert not unsupported.is_cacheable()
    assert result["metrics"]["completed_tasks"] == 2 and len(result["citations"]) == 2
    assert [run["evidence_count"] for run in result["agent_executions"]] == [5, 5]
    assert "wikipedia" in result["provider_warnings"][0] and "HTTP 503" in caplog.text
    assert len([e for e in events if e["data"].get("warnings")]) == 2
    repeat = client.post("/research", json=request).json()
    assert repeat["cache_hit"] and repeat["provider_warnings"] == result["provider_warnings"]
    assert repeat["citations"] == result["citations"]
    assert planner.call_count == model.stream.call_count == 1
    assert primary.invoke.call_count == wiki.call_count == 2
    with database_session() as db:
        created, expires = db.execute("SELECT created_at, expires_at FROM research_cache").fetchone()
        assert (datetime.fromisoformat(expires) - datetime.fromisoformat(created)).total_seconds() == 3600


@pytest.mark.parametrize("question,answer", [
    ("Explain plants using Wikipedia", "Plants [S1]"),
    ("Explain plants", "Unsupported"),
    ("Explain plants", "Plants [S1] [S99]"),
])
def test_essential_failure_or_bad_citations_not_cached(client, web, question, answer):
    web[-1].invoke.return_value = AIMessageChunk(content=answer)
    result = client.post("/research", json={"query": question}).json()
    assert result["status"] == "partial" and result["limitations"]
    assert client.get("/research/cache/stats").json()["total_writes"] == 0


def test_repeated_host_cannot_mask_failure(web):
    planner, primary, _, _ = web
    primary.invoke.side_effect = None
    primary.invoke.return_value = [
        {"title": "Plants", "content": f"Plants grow in sunlight {i}", "url": f"https://one.test/{i}"}
        for i in range(5)
    ]
    result = web_agent.run_web_agent(planner.return_value.tasks[0])
    assert result.status == "partial" and result.errors and not result.warnings


def test_cache_expiration_and_capacity_preserve_runs(client, web, monkeypatch):
    monkeypatch.setattr(settings, "CACHE_MAX_ENTRIES", 2)

    def ask(query):
        return client.post("/research", json={"query": query}).json()

    first = ask("Plants first")
    second = ask("Plants second")
    assert ask("Plants first")["cache_hit"]
    third = ask("Plants third")
    with database_session() as db:
        cached = {r[0] for r in db.execute("SELECT research_id FROM research_cache")}
        assert cached == {first["research_id"], third["research_id"]}
        db.execute("UPDATE research_cache SET expires_at='2000' WHERE research_id=?", (third["research_id"],))
    assert ask("Plants first")["cache_hit"]
    with database_session() as db:
        assert db.execute("SELECT count(*) FROM research_cache").fetchone()[0] == 1
        assert db.execute("SELECT id FROM research_runs WHERE id=?", (second["research_id"],)).fetchone()


def test_requested_caption_and_page_keep_context(monkeypatch):
    rows = [{"chunk_id": str(p), "page": p, "document_id": "d", "text": text}
            for p, text in [(1, "Context"), (2, "See Fig. 3"), (3, "Figure 30"), (6, "Figure 3: Plot")]]
    monkeypatch.setattr(hybrid_retriever, "retrieve_dense", lambda **kwargs: rows)
    monkeypatch.setattr(hybrid_retriever, "retrieve_sparse", lambda **kwargs: [])
    monkeypatch.setattr(hybrid_retriever, "rerank_documents", lambda **kw: kw["documents"][:kw["top_k"]])
    for query in ("Explain Fig. 3", "Explain page 6"):
        hits = hybrid_retriever.retrieve_hybrid(query, "w", top_k=2)
        assert [item["page"] for item in hits] == [6, 1]
    monkeypatch.setattr(visual_sources, "get_workspace_documents", lambda uid: {"d": {"filename": "doc.pdf"}})
    from app.storage.database import owner
    path = settings.IMAGES_DIR / owner.get() / "d" / "page_6_150dpi.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"page")
    sources = visual_sources.select_visual_sources("Explain Fig. 3", "w")
    assert len(sources) == 1 and sources[0]["image_path"] == str(path)
    describe = Mock(return_value="Chart data")
    monkeypatch.setattr("app.agents.multimodal_agent.describe_image", describe)
    task = ResearchTask(agent="multimodal", query="Explain Fig. 3", objective="Read")
    result = nodes.run_multimodal_agent(task, sources)
    describe.assert_called_once_with(path, document_id="d")
    assert result.evidence[0].page == 6 and result.evidence[0].content == "Chart data"


def test_playground_safe_markdown_and_tables(monkeypatch):
    import frontend.components as components

    source = "**Math** | Code\n---|---\n$x$<BR />ok<br>yes | `<br>`\n\n<script>alert()</script>"
    assert "$x$ · ok · yes | `<br>`" in math_markdown(source)
    assert "x · ok · yes | `<br>`" in pdf_math_text(source)
    assert math_markdown("outside<br>table") == "outside<br>table"
    api = Mock()
    api.retrieve.return_value = {"total_results": 1, "results": [
        {"filename": "test.pdf", "page": 2, "modality": "text", "text": source}
    ]}
    monkeypatch.setattr(components, "api", lambda: api)
    monkeypatch.setattr(components, "workspace_picker", lambda *a, **kw: dict(id="w", name="Test", description=""))
    monkeypatch.setattr(components, "read", lambda fn, *a: {
        "max_upload_size_mb": 10, "max_pdf_pages": 30
    } if fn is api.health else [
        dict(id="d", filename="test.pdf", status="completed", ingestion_result={})
    ])
    app = AppTest.from_file("../frontend/views/knowledge.py").run()
    next(item for item in app.text_input if item.label == "Search this workspace").set_value("page 2")
    next(item for item in app.button if item.label == "Retrieve evidence").click().run()
    assert not app.exception
    rendered = next(item.value for item in app.markdown if "**Math**" in item.value)
    assert "$x$ · ok · yes" in rendered and "&lt;script>" in rendered
