"""Offline regressions for explicit references, anonymous scope and vision quotas."""
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pymupdf
import pytest
from pydantic import SecretStr

from app.agents import document_agent, synthesizer
from app.agents.models import AgentResult, ResearchEvidence, ResearchPlan, ResearchTask
from app.agents.multimodal_agent import run_multimodal_agent
from app.config import settings
from app.graph.nodes import _include_visual_task
from app.ingestion.chunking import chunk_table
from app.ingestion.pipeline import ingest_pdf
from app.ingestion.table_processor import extract_table_elements
from app.rag.hybrid_retriever import retrieve_hybrid
from app.rag.references import caption_match, table_labels
from app.schemas import WorkspaceCreate
from app.services import cache, vision, visual_sources
from app.storage.database import database_session, owner
from app.storage.document import DocumentRepository
from app.storage.workspace import WorkspaceRepository


def matrix(page, caption, rows=2):
    if caption:
        page.insert_text((45, 75 if caption == "above" else 122+18*rows),
                         "Table IV: Measurement totals per sample.")
    for i, row in enumerate([("Group", "Baseline", "Final")] + [
            (f"Sample {k}", f"{k}.01", f"{k}.99") for k in range(rows)]):
        for x, value in zip((45, 140, 235), row):
            page.insert_text((x, 100+18*i), value)
        if caption:
            page.insert_text((335, 100+18*i), "Unrelated prose in the next column.")


@pytest.mark.parametrize("caption", ["above", "below", None])
def test_borderless_table(caption):
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        matrix(page, caption)
        table, = extract_table_elements(page, "d", "w", "paper.pdf", save_assets=False)
    assert table.metadata.get("table_label") == ("IV" if caption else None)
    assert "| Group | Baseline | Final |" in table.text
    assert "| Sample 1 | 1.01 | 1.99 |" in table.text and "Unrelated" not in table.text
    chunk, = chunk_table(table)
    assert chunk["parent_text"] == chunk["text"] == table.text
    if caption:
        assert caption_match("Explain the Measurement totals per sample table", chunk)
    else:
        assert "Table 1" not in table.text


def test_row_boundaries_and_identifiers(monkeypatch):
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        matrix(page, "above", 15)
        table, = extract_table_elements(page, "d", "w", "paper.pdf", save_assets=False)
    monkeypatch.setattr(settings, "CHUNK_SIZE", 180)
    chunks = chunk_table(table)
    assert len(chunks) > 1
    rows = []
    for c in chunks:
        assert c["metadata"]["table_label"] == "IV"
        assert c["page"] == 1 and c["document_id"] == "d" and c["modality"] == "table"
        assert c["text"].startswith("Table IV:") and "| Group | Baseline | Final |" in c["text"]
        assert c["parent_text"] == table.text
        rows.extend(line for line in c["text"].splitlines() if line.startswith("| Sample"))
    assert rows == [f"| Sample {i} | {i}.01 | {i}.99 |" for i in range(15)]
    assert table_labels("Tables 1 and 2, Table 3 on page 6, Table IV") == ["1", "2", "3", "iv"]


def test_authorized_legacy_page_recovery_and_cache(cloud, monkeypatch):
    workspace = WorkspaceRepository().create(WorkspaceCreate(name="Current")).id
    other = WorkspaceRepository().create(WorkspaceCreate(name="Other")).id
    uid = str(uuid4())
    path = settings.DOCUMENTS_DIR / owner.get() / uid / "original.pdf"
    path.parent.mkdir(parents=True)
    with pymupdf.open() as pdf:
        matrix(pdf.new_page(), "below")
        pdf.save(path)
    repo = DocumentRepository()
    repo.create(uid, workspace, "samples.pdf", "hash", str(path))
    repo.update_status(uid, "completed", {})
    query = "Table IV on page 1 in samples.pdf"
    result, = retrieve_hybrid(query, workspace)
    assert result["metadata"]["native_fallback"] and "1.99" in result["text"]
    assert not list(settings.TABLES_DIR.rglob("*.csv"))
    assert not retrieve_hybrid(query, other)
    assert not retrieve_hybrid("Table IV on page 1 in unknown.pdf", workspace)
    assert not retrieve_hybrid("Table IV on page 2", workspace)
    assert not retrieve_hybrid("Table IV", workspace)
    before = cache.generate_cache_key(query, workspace_id=workspace)
    repo.update_status(uid, "completed", {"reference_pages": {"tables": {"iv": 1}}})
    assert before != cache.generate_cache_key(query, workspace_id=workspace)
    monkeypatch.setattr(cloud, "search", Mock(side_effect=TimeoutError))
    recovered, = retrieve_hybrid("Table IV", workspace)
    assert recovered["metadata"]["native_fallback"] and recovered["rerank_warning"]
    assert visual_sources.select_visual_sources(query, workspace)[0]["modality"] == "table"
    with monkeypatch.context() as patch:
        patch.setattr(cache, "CACHE_PIPELINE_VERSION", "2")
        previous = cache.generate_cache_key(query, workspace_id=workspace)
    assert previous != cache.generate_cache_key(query, workspace_id=workspace)


@pytest.fixture
def primary(monkeypatch):
    monkeypatch.setattr(settings, "MAX_VISION_CALLS", 10)
    monkeypatch.setattr(settings, "MAX_INGESTION_VISION_CALLS", 5)
    monkeypatch.setattr(settings, "VISION_MIN_INTERVAL", 0)
    monkeypatch.setattr(vision, "_next_request", {})
    model = Mock()
    model.invoke.return_value = SimpleNamespace(content="Description")
    monkeypatch.setattr(vision, "get_vision_llm", lambda: model)
    return model


def test_vision_reservation_and_cached_research(primary):
    for i in range(5):
        vision._describe(bytes([i]), "groq", "doc", ingestion=True)
    with pytest.raises(vision.IngestionVisionLimit):
        vision._describe(b"later", "groq", "doc", ingestion=True)
    for i in range(5, 10):
        vision._describe(bytes([i]), "groq", "doc")
    assert vision._describe(bytes([0]), "groq", "doc") == "Description"
    with pytest.raises(vision.DocumentVisionLimit):
        vision._describe(b"new", "groq", "doc")
    assert primary.invoke.call_count == 10
    with database_session() as db:
        assert dict(db.execute("SELECT * FROM vision_usage")) == {"doc": 10, "ingestion:doc": 5}


def test_retry_fallback_and_cached_success(monkeypatch, primary):
    monkeypatch.setattr(settings, "VISION_MAX_RETRIES", 1)
    monkeypatch.setattr(settings, "VISION_OPENROUTER_FALLBACK", True)
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", SecretStr("fake"))
    monkeypatch.setattr(vision, "_retry_after", lambda _: 0)
    secondary = Mock()
    failure = RuntimeError()
    failure.status_code = 503
    primary.invoke.side_effect = failure
    secondary.invoke.return_value = SimpleNamespace(content="A diagram", response_metadata={})
    monkeypatch.setattr(vision, "OpenRouterVision", lambda: secondary)
    assert vision._describe(b"chart", "groq", "doc", ingestion=True) == "A diagram"
    assert vision._describe(b"chart", "groq", "doc") == "A diagram"
    assert primary.invoke.call_count == 2 and secondary.invoke.call_count == 1
    with database_session() as db:
        assert dict(db.execute("SELECT * FROM vision_usage")) == {"doc": 3, "ingestion:doc": 3}


def test_late_figure_after_ingestion_limit(cloud, primary, monkeypatch):
    monkeypatch.setattr(settings, "VISION_PROVIDER", "groq")
    monkeypatch.setattr(settings, "MAX_INGESTION_VISION_CALLS", 1)
    workspace = WorkspaceRepository().create(WorkspaceCreate(name="Figures")).id
    uid = str(uuid4())
    path = settings.DOCUMENTS_DIR / owner.get() / uid / "original.pdf"
    path.parent.mkdir(parents=True)
    with pymupdf.open() as pdf:
        for number in range(1, 4):
            page = pdf.new_page()
            page.insert_text((60, 75), f"Figure {number}. Example diagram")
            page.draw_line((50, 100), (120, 160))
            page.draw_line((120, 160), (170, 100))
            page.draw_line((170, 100), (210, 210))
        pdf.save(path)
    repo = DocumentRepository()
    repo.create(uid, workspace, "example.pdf", "hash", str(path))
    stats = ingest_pdf(path, uid, workspace, "example.pdf", False, True)
    repo.update_status(uid, stats["status"], stats)
    assert primary.invoke.call_count == 1
    assert stats["status"] == "partial" and stats["modalities"]["text"] >= 3
    assert any("reserved for research" in warning for warning in stats["warnings"])
    task = ResearchTask(agent="multimodal", query="Explain Figure 3", objective="Inspect")
    sources = visual_sources.select_visual_sources(task.query, workspace)
    assert [s["page"] for s in sources] == [3]
    for _ in range(2):
        visual = run_multimodal_agent(task, sources)
        assert visual.status == "completed" and visual.evidence[0].page == 3
    assert primary.invoke.call_count == 2
    with database_session() as db:
        assert dict(db.execute("SELECT * FROM vision_usage")) == {uid: 2, "ingestion:"+uid: 1}


def test_citations_resolve_prose_only():
    item = ResearchEvidence(source_type="document", title="Test", content="Prose")
    sources = {"S1": item, "S6": item}
    answer = "Evidence (S1) and (S6), also [S1] and 【S6】. Unknown (S99)."
    citations, invalid = synthesizer.extract_citations(answer, sources)
    assert [c.citation_id for c in citations] == ["S1", "S6"] and invalid == ["S99"]
    assert synthesizer._format_citations(answer, sources) == (
        "Evidence [S1] and [S6], also [S1] and [S6]. Unknown [unverified citation].")
    ignored = ("$x=(S1)$ and f(S1), x = (S1) + (S6), a[S1], Section (S1), sample (S6), "
               "variable (S1), [S6](url), \x60call (S1)\x60\n\n" + chr(96)*3 + "\n(S6)\n" + chr(96)*3)
    assert synthesizer.extract_citations(ignored, sources) == ([], [])


def test_unsupported_table_is_partial(monkeypatch):
    item = ResearchEvidence(source_type="document", title="Paper", content="Table 2 is discussed.")
    query = "Explain Table 2 on page 5"
    agent = AgentResult(task_id="t", agent="document", query=query, status="completed", evidence=[item])
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(content="A claim (S1).")
    monkeypatch.setattr(synthesizer, "get_text_llm", lambda: llm)
    result = synthesizer.synthesize_research(query, [agent])
    assert result.status == "partial" and any("table citation" in s for s in result.limitations)


def test_planning_preserves_reference_and_late_rows(monkeypatch):
    query = "Explain Table 12 in scores.pdf on page 9"
    plan = ResearchPlan(objective="Test", reasoning="Test", tasks=[
        ResearchTask(agent="web", query="generic", objective="Test")])
    _include_visual_task(plan, {"query": query, "documents_available": True})
    task = plan.tasks[0]
    assert task.agent == "document" and task.query == query
    header = "Table 12. Scores\nPage 9\n\n| Item | Score |\n| --- | --- |\n"
    last = "| Final | 98.75 |"
    row = {"text": header + "| Other | 0 |\n"*500 + last, "child_text": header + last,
           "metadata": {"table_label": "12"}, "page": 9, "document_id": "doc",
           "filename": "scores.pdf", "modality": "table"}
    monkeypatch.setattr(document_agent, "retrieve_hybrid", Mock(return_value=[row]))
    result = document_agent.run_document_agent(task, "workspace")
    evidence, = result.evidence
    assert evidence.content == header + last and evidence.metadata["table_excerpt"]
    context, _ = synthesizer.build_evidence_context([evidence], "quick", query)
    assert last in context and '"truncated": true' in context
