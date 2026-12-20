"""Optional local paper check. No PDF is bundled, copied or modified."""
from decimal import Decimal
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.agents import synthesizer
from app.agents.document_agent import run_document_agent
from app.agents.models import ResearchTask
from app.agents.multimodal_agent import run_multimodal_agent
from app.ingestion.pipeline import ingest_pdf
from app.rag.hybrid_retriever import retrieve_hybrid
from app.rag.references import published_table
from app.schemas import WorkspaceCreate
from app.services import visual_sources
from app.storage.document import DocumentRepository
from app.storage.workspace import WorkspaceRepository


@pytest.mark.skipif(not os.getenv("NEXORA_TEST_PDF"), reason="optional external research paper")
def test_published_tables_and_figures(cloud, monkeypatch, tmp_path):
    original = Path(os.environ["NEXORA_TEST_PDF"])
    before = original.stat()
    workspace = WorkspaceRepository().create(WorkspaceCreate(name="Paper")).id
    uid = str(uuid4())
    repo = DocumentRepository()
    repo.create(uid, workspace, original.name, "sample", str(original))
    stats = ingest_pdf(original, uid, workspace, original.name, False, False)
    repo.update_status(uid, stats["status"], stats)
    print(stats["total_elements"], stats["total_chunks"], stats["reference_pages"])
    assert stats["total_chunks"] == len(cloud.points)
    assert stats["reference_pages"]["figures"].items() >= {"4": 5, "5": 6}.items()
    records = [json.loads(hit["payload"]) for hit in cloud.points.values()]
    page_tables = [r for r in records if r["page"] == 5 and r["modality"] == "table"]
    assert {published_table(r) for r in page_tables} == {"1", "2"}
    assert len({r["parent_id"] for r in page_tables}) == 2
    assert sum("27.94" in r["text"] for r in records if r["page"] == 5) == 1
    assert any("48.4 | 27.2" in r["text"] for r in records if published_table(r) == "8")
    # Keep the original insertion-order ranking for the baseline miss. Substitute
    # only this read-only file for the managed upload path after workspace checks.
    query = "Compare Table 2 on page 5"
    with monkeypatch.context() as patch:
        patch.setattr("app.rag.table_lookup._original_file", lambda doc: original if doc["id"] == uid else None)
        missing = run_document_agent(ResearchTask(agent="document", query=query, objective=query), workspace)
        recovered, = missing.evidence
        assert recovered.metadata["native_fallback"] and "| 18 layers | 27.94 | 27.88 |" in recovered.content
        assert "| 34 layers | 28.54 | 25.03 |" in recovered.content
        assert retrieve_hybrid("Table 2", workspace)[0]["metadata"]["native_fallback"]
    # Place all table children inside both candidate pools, below unrelated prose.
    ids = [k for k, row in cloud.points.items() if published_table(json.loads(row["payload"]))
           in {"1", "2", "3", "6"}]
    first = list(cloud.points)[:9] + ids
    cloud.points = {k: cloud.points[k] for k in first + list(cloud.points)}
    for label, page, expected in (("1", 5, "FLOPs"), ("2", 5, "27.94"),
                                  ("3", 6, "28.07"), ("6", 7, "CIFAR-10")):
        match, = retrieve_hybrid(f"Table {label} on page {page}", workspace, top_k=1)
        assert published_table(match) == label and match["page"] == page
        assert match["retrieval_sources"] == ["dense", "sparse"]
        assert match["rrf_score"] > 0 and match["rerank_rank"] > 8
        assert match["parent_text"] == match["text"] and expected in match["text"]
        if label == "1":
            assert match["context_expanded"] and "conv1" in match["text"]
            assert "1.8×10^9" in match["text"]
    assert [published_table(r) for r in retrieve_hybrid("Tables 1 and 2", workspace)] == ["1", "2"]
    doc = run_document_agent(ResearchTask(agent="document", query=query, objective=query), workspace)
    rendered = []

    def render(file_path, page_number):
        rendered.append(page_number)
        return tmp_path / "mock.png"

    monkeypatch.setattr(visual_sources, "render_visual_page", render)
    visual = run_multimodal_agent(ResearchTask(agent="multimodal", query=query, objective=query),
                                  visual_sources.select_visual_sources(query, workspace))
    assert not rendered and visual.evidence[0].source_type == "table"
    item, = synthesizer.aggregate_evidence([visual, doc])
    assert item.metadata["table_label"] == "2"
    assert item.document_id == uid and item.page == 5
    context, _ = synthesizer.build_evidence_context([item], "quick")
    content = json.loads(context)["content"]
    assert "Top-1 error (%, 10-crop testing) on ImageNet validation." in content
    assert "|  | plain | ResNet |" in content
    values = [[cell.strip() for cell in line.strip("|").split("|")]
              for line in content.splitlines()[-2:]]
    assert values == [["18 layers", "27.94", "27.88"], ["34 layers", "28.54", "25.03"]]
    assert [Decimal(a)-Decimal(b) for _, a, b in values] == [Decimal("0.06"), Decimal("3.51")]

    def answer(messages):
        assert "| 34 layers | 28.54 | 25.03 |" in messages[-1].content
        return SimpleNamespace(content="Improvements are 0.06 and 3.51 percentage points (S1).")

    monkeypatch.setattr(synthesizer, "get_text_llm", lambda: SimpleNamespace(invoke=answer))
    result = synthesizer.synthesize_research(query, [doc, visual])
    assert result.status == "completed" and result.answer.endswith("[S1].")
    assert result.citations[0].metadata["table_label"] == "2"
    for q, p in (("Figure 4 on page 5", 5), ("Figure 5", 6)):
        source, = visual_sources.select_visual_sources(q, workspace)
        assert source["page"] == p
    assert rendered == [5, 6]
    assert before.st_mtime_ns == original.stat().st_mtime_ns
