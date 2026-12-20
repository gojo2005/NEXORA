"""
This file tests the document ingestion pipeline of NEXORA.
It creates a controlled PDF containing text and a table,
indexes it and verifies that Hybrid RAG retrieves its content.
"""

from uuid import uuid4

import pymupdf
import pytest

from app.ingestion import chunking
from app.ingestion.metadata import DocumentElement
from app.ingestion.pipeline import ingest_pdf

from app.rag.hybrid_retriever import retrieve_hybrid

from app.rag.vector_store import delete_workspace_vectors

from app.storage.file_storage import delete_document_files


def test_chunk_budget_stops_before_processing_remaining_elements(monkeypatch):
    monkeypatch.setattr(chunking, "MAX_DOCUMENT_CHUNKS", 2)
    item = DocumentElement(document_id="doc", workspace_id="space", filename="sample.pdf",
                           page=1, modality="text", text="Text")
    table = item.model_copy(update={"modality": "table"})
    assert len(chunking.chunk_document_elements([item, table])) == 2
    for extra in (item, table):
        with pytest.raises(ValueError, match="2-chunk"):
            chunking.chunk_document_elements([item, table, extra])


def test_pdf_ingestion(tmp_path, direct_index):
    """Verify native text and structured table ingestion."""

    workspace_id = str(uuid4())

    document_id = str(uuid4())

    pdf_path = tmp_path / "research_sample.pdf"

    # ==========================================
    # Create a controlled test PDF
    # ==========================================

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (50, 50),
            "Transformer Research",
            fontsize=18
        )

        page.insert_textbox(
            pymupdf.Rect(50, 80, 550, 170),
            (
                "Transformers use self-attention to "
                "capture relationships between tokens. "
                "Multi-head attention allows the model "
                "to learn different representations."
            ),
            fontsize=12
        )

        # Create a simple bordered table
        rows = [
            ["Model", "Accuracy", "Latency"],
            ["BERT", "91.2%", "120 ms"],
            ["RoBERTa", "93.5%", "150 ms"],
            ["DistilBERT", "89.8%", "65 ms"]
        ]

        x_start = 50
        y_start = 200
        cell_width = 150
        cell_height = 35

        for row_index, row in enumerate(rows):

            for column_index, value in enumerate(row):

                x = x_start + column_index * cell_width

                y = y_start + row_index * cell_height

                rectangle = pymupdf.Rect(
                    x,
                    y,
                    x + cell_width,
                    y + cell_height
                )

                page.draw_rect(
                    rectangle,
                    color=(0, 0, 0),
                    width=1
                )

                page.insert_text(
                    (x + 8, y + 22),
                    value,
                    fontsize=11
                )

        pdf.save(str(pdf_path))

    try:

        # ==========================================
        # Execute ingestion
        # ==========================================

        result = ingest_pdf(
            file_path=pdf_path,
            document_id=document_id,
            workspace_id=workspace_id,
            filename="research_sample.pdf",
            enable_ocr=False,
            enable_vision=False
        )

        print("\nIngestion result:")

        print(result)

        assert result["total_pages"] == 1

        assert result["total_chunks"] > 0

        assert result["modalities"].get("text", 0) > 0

        assert result["modalities"].get("table", 0) > 0

        # ==========================================
        # Execute Hybrid RAG
        # ==========================================

        results = retrieve_hybrid(
            query="What is the accuracy of RoBERTa?",
            workspace_id=workspace_id,
            top_k=5
        )

        print("\nRetrieved evidence:")

        for item in results:

            print(
                item["modality"],
                item["page"],
                item["text"]
            )

        assert results

        assert any(
            "93.5%" in item["text"]
            and item["modality"] == "table"
            for item in results
        )

        print(
            "\nPDF ingestion integration test passed!"
        )

    finally:

        delete_workspace_vectors(workspace_id)

        delete_document_files(document_id)
