"""
This file implements structured table extraction for NEXORA.
It detects PDF tables, preserves their row-column relationships,
and stores both searchable Markdown and original CSV data.
"""

from uuid import uuid4

import csv
import pymupdf

from app.config import settings
from app.storage.database import owner
from app.ingestion.metadata import DocumentElement
from app.ingestion.table_layout import borderless, captions, nearby, ruled, table_words


def _has_flow_connector(table, row: list, drawings: list[dict]) -> bool:
    """PyMuPDF can infer an empty cell between two connected diagram nodes."""
    for i in range(1, len(row) - 1):
        cell = table.rows[0].cells[i]
        if row[i] or not (row[i - 1] and row[i + 1] and cell):
            continue
        gap = pymupdf.Rect(cell)
        for drawing in drawings:
            for item in drawing["items"]:
                if item[0] != "l":
                    continue
                start, end = item[1:3]
                left, right = sorted((start.x, end.x))
                if (
                    abs(start.y - end.y) <= 1
                    and gap.y0 + 2 < start.y < gap.y1 - 2
                    and right - left >= gap.width / 2
                    and gap.x0 - 2 <= left < right <= gap.x1 + 2
                    and (left <= gap.x0 + 2 or right >= gap.x1 - 2)
                ):
                    return True
    return False


def extract_table_elements(
    page: pymupdf.Page,
    document_id: str,
    workspace_id: str,
    filename: str,
    *, save_assets: bool = True
) -> list[DocumentElement]:
    """Extract and preserve tables from a PDF page."""

    elements = []

    output_directory = settings.TABLES_DIR / owner.get() / document_id
    labels = captions(page)
    drawings = page.get_drawings()
    words = table_words(page)
    accepted = set()

    def add(rect, rows, caption, method):
        if caption and (not caption.label or caption.label in accepted):
            return
        if any((rect & pymupdf.Rect(e.bbox)).get_area() > .3 * min(
                rect.get_area(), pymupdf.Rect(e.bbox).get_area()) for e in elements):
            return
        rows = [[" ".join((c or "").split()) for c in row] for row in rows]
        if not rows or len(rows[0]) < 2 or not any(any(row) for row in rows):
            return
        lines = ["| " + " | ".join(cell.replace("|", r"\|") for cell in row) + " |" for row in rows]
        lines.insert(1, "| " + " | ".join(["---"] * len(rows[0])) + " |")
        title = caption.text if caption else "Unnumbered table"
        text = title + f"\nPage {page.number + 1}\n\n" + "\n".join(lines)
        if len(text) > 20000:
            return  # Leave the original text available.
        uid = str(uuid4())
        path = output_directory / (uid + ".csv")
        if save_assets:
            output_directory.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows(rows)
        metadata = {"rows": len(rows), "columns": len(rows[0]), "column_names": rows[0],
                    "extraction": method}
        if caption:
            accepted.add(caption.label)
            metadata.update(table_label=caption.label, caption=caption.text,
                            caption_bbox=tuple(caption.rect))
        elements.append(DocumentElement(
            element_id=uid, document_id=document_id, workspace_id=workspace_id, filename=filename,
            page=page.number+1, modality="table", text=text, bbox=tuple(rect),
            metadata=metadata, asset_path=str(path) if save_assets else None,
        ))

    for rect, rows, caption in ruled(drawings, words, labels):
        add(rect, rows, caption, "rules")

    try:
        tables = page.find_tables().tables
    except (ValueError, RuntimeError):
        tables = []
    for table in tables:
        rect = pymupdf.Rect(table.bbox)
        cap = nearby(rect, labels)
        if cap and not cap.label:
            continue
        try:
            rows = table.extract()
        except (ValueError, RuntimeError):
            continue
        if not rows or len(rows[0]) < 2:
            continue
        if cap and len(rows) == 1:
            # One fragment cannot substantiate an entire published table.
            continue
        if len(rows) == 1 and _has_flow_connector(table, rows[0], drawings):
            continue
        # Plot axes and connected shapes often enclose many empty grid cells.
        populated = sum(sum(bool(v) for v in row) >= 2 for row in rows)
        if populated < max(1, len(rows) * .5):
            continue
        add(rect, rows, cap, "grid")

    for rect, rows, caption in borderless(words, labels):
        add(rect, rows, caption, "alignment")
    return elements
