"""Regression checks for ranking math, answer controls and vision degradation."""

import json
from io import BytesIO
from math import log2
from unittest.mock import Mock
from uuid import uuid4

import pymupdf
import pytest
from PIL import Image

from app.ingestion.pipeline import ingest_pdf
from app.services.vision import extract_response_text
from evaluation.answer_evaluation import evaluate, judge_cases
from evaluation.benchmark_retrieval import corpus
from evaluation.common import ROOT, summary
from evaluation.retrieval_metrics import score


def test_rank_metrics():
    values = score(["x", "a", "a", "b"], {"a", "b"}, 3)
    assert values["precision"] == pytest.approx(1 / 3)
    assert values["recall"] == values["rr"] == 0.5
    assert values["ndcg"] == pytest.approx((1 / log2(3)) / (1 + 1 / log2(3)))
    assert not any(score([], {"a"}, 3).values())
    assert score(["a", "b"], {"a", "b"}, 2)["ndcg"] == 1
    assert summary(range(1, 21))["p95_ms"] == 19


def test_dataset_integrity():
    data = json.loads((ROOT / "golden_dataset.json").read_text(encoding="utf-8"))
    passages = corpus(data["documents"])
    ids = {p["passage"] for p in passages}
    assert len(ids) == len(passages)
    assert len({q["question"] for q in data["queries"]}) >= 20
    for case in data["queries"]:
        assert case["relevant"] and set(case["relevant"]) <= ids
    assert all(p["text"] in p["parent_text"] for p in passages)


def test_citation_checks():
    result = evaluate(["Correct [S2]", "Unknown [S9]", "Other"],
                      {"S1": "Correct", "S2": "Other"}, ["Correct"])
    assert result["identifier_validity"] == 0.5
    assert result["coverage"] == pytest.approx(1 / 3)
    assert result["citation_exact_support"] == 0
    assert result["relevance_proxy"] == 1
    assert result["unsupported_candidates"] == [2]
    assert evaluate(["Fact"], {"S1": "Fact"}, ["Fact"])["identifier_validity"] is None


def test_judge_budget(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("app.services.llm.get_text_llm", factory)
    cases = [dict(question="Test?", claims=["Fact"], evidence={"S1": "Fact"}) for _ in range(3)]
    judge_cases(cases, 0)
    factory.assert_not_called()
    provider = Mock()
    provider.return_value.invoke.side_effect = TimeoutError()
    monkeypatch.setattr("langchain_groq.ChatGroq", provider)
    judge_cases(cases, 2)
    assert provider.call_args.kwargs["max_retries"] == 0
    assert provider.return_value.invoke.call_count == 2
    assert cases[0]["judge_error"] == "TimeoutError" and "judge_error" not in cases[2]


def test_vision_response_blocks():
    assert extract_response_text([
        "Label", {"type": "thinking", "text": "private"},
        {"type": "text", "text": None}, {"type": "text", "text": "Axis"}
    ]) == "Label\nAxis"


def test_vision_fallback_cache(monkeypatch, tmp_path):
    from app.config import settings
    from app.services import vision

    monkeypatch.setattr(settings, "VISION_PROVIDER", "groq")
    monkeypatch.setattr(settings, "VISION_GEMINI_FALLBACK", True)
    primary, fallback = Mock(), Mock()
    primary.invoke.side_effect = TimeoutError()
    fallback.invoke.return_value.content = "Gemini result"
    monkeypatch.setattr(vision, "get_vision_llm", lambda: primary)
    monkeypatch.setattr(vision, "get_gemini_llm", lambda: fallback)
    image = tmp_path / "sample.png"
    Image.new("RGB", (128, 128), "red").save(image)
    assert vision.describe_image(image) == "Gemini result"
    primary.invoke.side_effect = None
    primary.invoke.return_value.content = "Groq result"
    assert vision.describe_image(image) == vision.describe_image(image) == "Groq result"
    assert primary.invoke.call_count == 2
    fallback.invoke.assert_called_once()
    original = vision.get_cache_path(b"sample")
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "other")
    assert vision.get_cache_path(b"sample") != original


def test_vision_timeout_preserves_ingestion(monkeypatch, tmp_path):
    monkeypatch.setattr("app.config.settings.VISION_GEMINI_FALLBACK", False)
    provider = Mock()
    provider.invoke.side_effect = TimeoutError("private error")
    monkeypatch.setattr("app.services.vision.get_vision_llm", lambda: provider)
    monkeypatch.setattr("app.ingestion.pipeline.add_documents",
                        lambda documents, workspace_id: list(range(len(documents))))
    path = tmp_path / "vision.pdf"
    image = BytesIO()
    Image.new("RGB", (256, 256), "blue").save(image, format="PNG")
    with pymupdf.open() as pdf:
        for _ in range(2):
            page = pdf.new_page()
            page.insert_textbox((40, 40, 520, 140), "Native document text for a controlled test. " * 4)
            page.insert_image((40, 160, 296, 416), stream=image.getvalue())
        pdf.save(path)
    result = ingest_pdf(path, str(uuid4()), str(uuid4()), path.name,
                        enable_ocr=False, enable_vision=True)
    provider.invoke.assert_called_once()
    assert result["status"] == "partial"
    assert result["modalities"]["text"] and result["modalities"]["image"]
    assert result["total_chunks"] > 0
    assert "TimeoutError" in str(result["warnings"])
    assert "private error" not in str(result["warnings"])
