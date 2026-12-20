"""Verify stored reports and HTTP exports against isolated SQLite records."""

import re
from urllib.parse import quote

import pymupdf
import pytest

from app.config import settings
from app.reports.models import ResearchReport
from app.schemas import ResearchResponse
from app.storage.database import database_session
from app.storage.research import ResearchRepository


@pytest.fixture(autouse=True)
def forbid_generation(monkeypatch):
    def unexpected_call(*args, **kwargs):
        pytest.fail("Report generation invoked an LLM")

    monkeypatch.setattr("app.agents.synthesizer.get_text_llm", unexpected_call)
    monkeypatch.setattr("app.agents.supervisor.get_text_llm", unexpected_call)
    monkeypatch.setattr("app.services.llm.get_text_llm", unexpected_call)
    monkeypatch.setattr("app.services.llm.get_vision_llm", unexpected_call)


def save(response):
    repository = ResearchRepository()
    repository.create(response.research_id, response.query, response.mode)
    assert repository.save_response(
        response, response.cache_hit, response.cached_from_research_id
    )


@pytest.mark.parametrize("status,cached", [
    ("completed", False), ("partial", False), ("completed", True)
])
def test_report_exports(client, status, cached):
    url = "https://example.org/" + "a" * 650 + "?x=1&y=2"
    research_id = 'study 01";bad=1'
    response = ResearchResponse(
        research_id=research_id, query="What did the study find?", mode="deep",
        status=status, cache_hit=cached,
        cached_from_research_id="original" if cached else None,
        answer="**Findings** [S1] [S2]\n\n" + "Long paragraph. " * 1200 + "End marker",
        citations=[
            dict(citation_id="S1", evidence_id="a", source_type="web", title="Web", url=url),
            dict(citation_id="S2", evidence_id="b", source_type="document",
                 title="Study", filename="sample.pdf", page=3)
        ],
        limitations=["Limited data"] if status == "partial" else [],
        metrics={"total_citations": 2, "total_evidence": 2}
    )
    save(response)
    path = "/reports/" + quote(research_id, safe="")
    before = ResearchRepository().get_by_id(research_id)
    result = client.get(path)
    assert result.status_code == 200
    report = ResearchReport.model_validate(result.json())
    assert report.generated_at.tzinfo
    assert report.model_dump(exclude={"title", "generated_at"}) == response.model_dump()

    markdown = client.get(path + "/markdown")
    pdf = client.get(path + "/pdf")
    for download, media, suffix in [
        (markdown, "text/markdown", "md"), (pdf, "application/pdf", "pdf")
    ]:
        assert download.status_code == 200
        assert download.headers["content-type"].startswith(media)
        assert re.fullmatch(
            rf'attachment; filename="nexora-research-study-01-bad-1\.{suffix}"',
            download.headers["content-disposition"]
        )
    assert response.answer in markdown.text
    assert url in markdown.text
    assert "sample.pdf" in markdown.text and "Page 3" in markdown.text
    if cached:
        assert "Original research ID: original" in markdown.text
    assert pdf.content.startswith(b"%PDF-")
    with pymupdf.open(stream=pdf.content, filetype="pdf") as document:
        assert len(document) > 2 and not document.is_repaired
        content = "\n".join(page.get_text() for page in document)
        assert all(value in content for value in ("[S1]", "[S2]", "sample.pdf", "Page 3", "End marker"))
        assert url in [link.get("uri") for page in document for link in page.get_links()]
        for page in document:
            assert f"Page {page.number + 1}" in page.get_text()
            assert all(block[2] <= page.rect.width for block in page.get_text("blocks"))
    assert not list(settings.REPORTS_DIR.iterdir())
    assert ResearchRepository().get_by_id(research_id) == before
    assert ResearchRepository().count_runs() == 1


def test_minimal_report(client):
    save(ResearchResponse(
        research_id="minimal", mode="quick", query="Question",
        answer="Answer", status="completed"
    ))
    report = client.get("/reports/minimal").json()
    assert report["plan"] is None and report["citations"] == []
    assert "No sources recorded" in client.get("/reports/minimal/markdown").text
    assert client.get("/reports/minimal/pdf").content.startswith(b"%PDF-")


@pytest.mark.parametrize("state,expected", [
    ("missing", 404), ("pending", 409), ("running", 409), ("failed", 409),
    ("corrupted", 500), ("unavailable", 500)
])
def test_unavailable_report(client, state, expected):
    repository = ResearchRepository()
    if state != "missing":
        repository.create("id", "Question", "quick")
    if state == "running":
        repository.mark_running("id")
    if state in {"failed", "corrupted", "unavailable"}:
        with database_session() as connection:
            connection.execute(
                "UPDATE research_runs SET status=?, response_json=? WHERE id='id'",
                ("failed" if state == "failed" else "completed",
                 None if state == "unavailable" else "private-corrupt-value")
            )
    for suffix in ("", "/markdown", "/pdf"):
        result = client.get("/reports/id" + suffix)
        assert result.status_code == expected
        assert "private" not in result.text and "Traceback" not in result.text
