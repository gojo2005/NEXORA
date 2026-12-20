"""Bounded, read-only recovery of published tables missing from the candidate pool."""
import json
from pathlib import Path

import pymupdf

from app.config import settings
from app.ingestion.chunking import chunk_table
from app.ingestion.image_processor import pdf_lock, raster_regions
from app.ingestion.table_processor import extract_table_elements
from app.rag.references import named_documents, published_table
from app.storage.database import database_session, owner
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _original_file(document) -> Path | None:
    """Only accept the server-managed file in this session's document directory."""
    root = (settings.DOCUMENTS_DIR / owner.get()).resolve()
    path = (root / document["id"] / "original.pdf").resolve()
    if path.is_relative_to(root) and path.is_file() and Path(document["file_path"]).resolve() == path:
        return path
    return None


def recover_tables(query: str, workspace_id: str, pages: list[int],
                   labels: list[str], candidates: list[dict]) -> list[dict]:
    """Only open active originals selected by the session database. No provider calls."""
    with database_session() as db:
        rows = db.execute("""
            SELECT id, filename, file_path, ingestion_result FROM documents
            WHERE workspace_id=? AND status IN ('completed','partial') ORDER BY id
        """, (workspace_id,)).fetchall()
    documents = {row["id"]: row for row in rows}
    eligible = named_documents(query, documents)
    results = [r for r in candidates if r.get("document_id") in eligible
               and r.get("workspace_id") == workspace_id]
    if not labels:
        return results
    # Search documents already identified by the retrievers first.
    order = dict.fromkeys([r["document_id"] for r in results] + sorted(eligible))
    remaining = 3
    for uid in order:
        doc = documents[uid]
        indexed = json.loads(doc["ingestion_result"]).get("reference_pages", {}).get("tables", {})
        wanted = pages or list(dict.fromkeys(indexed[t] for t in labels if t in indexed))
        for number in wanted[:3]:
            if not remaining:
                return results
            found = {published_table(r) for r in results
                     if r["document_id"] == uid and r.get("page") == number}
            expected = labels if pages else [t for t in labels if indexed.get(t) == number]
            if found.issuperset(expected) or not 1 <= number <= settings.MAX_PDF_PAGES:
                continue
            try:
                path = _original_file(doc)
                if not path:
                    continue
                remaining -= 1
                with pdf_lock, pymupdf.open(path) as pdf:
                    if number > len(pdf) or pdf.needs_pass:
                        continue
                    page = pdf[number-1]
                    raster_regions(page)
                    if len(page.get_text()) > 50000 or len(page.get_bboxlog()) > 12000:
                        continue
                    tables = extract_table_elements(page, uid, workspace_id, doc["filename"],
                                                    save_assets=False)
                for table in tables:
                    label = table.metadata.get("table_label", "").casefold()
                    if label in labels and label not in found:
                        chunk = chunk_table(table)[0]
                        chunk["chunk_id"] = f"native-{uid}-{number}-{label}"
                        chunk["metadata"]["native_fallback"] = True
                        results.append(chunk)
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("Native table fallback unavailable (%s).", type(exc).__name__)
    return results
