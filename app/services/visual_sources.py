"""
This file implements retrieval-guided visual source selection.
It identifies relevant PDF pages using Hybrid RAG and renders
selected pages for the Multimodal Research Agent.
"""

import json
import pymupdf

from pathlib import Path
from app.ingestion.image_processor import pdf_lock, raster_regions

from app.config import settings
from app.rag.references import (extract_requested_pages, figure_labels, figure_match,
                                named_documents, published_table, table_labels)
from app.ingestion.image_processor import page_pixmap
from app.rag.hybrid_retriever import retrieve_hybrid

from app.storage.database import database_session, owner

from app.utils.logger import get_logger


logger = get_logger(__name__)


MAX_VISUAL_SOURCES = 3

VISUAL_RETRIEVAL_TOP_K = 12

RENDER_DPI = 150




# ==========================================
# Step 2: Retrieve workspace documents
# ==========================================

def get_workspace_documents(
    workspace_id: str
) -> dict:
    """Load eligible documents from the requested workspace."""

    with database_session() as connection:

        rows = connection.execute(
            """
            SELECT
                id,
                filename,
                file_path, ingestion_result
            FROM documents
            WHERE workspace_id = ?
            AND status IN ('completed', 'partial')
            """,
            (workspace_id,)
        ).fetchall()

    documents = {}

    for row in rows:

        documents[row[0]] = {
            "document_id": row[0],
            "filename": row[1],
            "file_path": row[2],
            "figures": json.loads(row[3]).get("reference_pages", {}).get("figures", {})
        }

    return documents


# ==========================================
# Step 3: Render and cache PDF pages
# ==========================================

def render_visual_page(
    file_path: str,
    page_number: int
) -> Path:
    """Render a PDF page into a reusable PNG image."""

    pdf_path = Path(file_path).resolve()

    if not pdf_path.is_file():

        raise FileNotFoundError(
            "Original PDF file not found."
        )

    # Store rendered pages beside the original PDF.

    cache_directory = (
        pdf_path.parent / "visual_cache"
    )

    cache_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    image_path = (
        cache_directory
        / f"page_{page_number}_{RENDER_DPI}dpi.png"
    )

    with pdf_lock:

        with pymupdf.open(str(pdf_path)) as document:

            if not 1 <= page_number <= len(document):

                raise ValueError(
                    "Invalid PDF page number."
                )

            # Reuse an existing rendered image.

            if image_path.is_file():

                return image_path

            # PyMuPDF uses zero-based page indexing.

            page = document.load_page(
                page_number - 1
            )

            raster_regions(page)
            pixmap = page_pixmap(page, RENDER_DPI)

            pixmap.save(str(image_path))

    return image_path


# ==========================================
# Step 4: Intelligent Visual Source Selection
# ==========================================

def select_visual_sources(
    query: str,
    workspace_id: str
) -> list[dict]:
    """Select relevant document pages for visual analysis."""

    logger.info(
        "Selecting visual sources for workspace: %s",
        workspace_id
    )

    if not workspace_id:

        raise ValueError(
            "Workspace ID is required."
        )

    documents = get_workspace_documents(
        workspace_id
    )
    eligible = named_documents(query, documents)
    documents = {k: v for k, v in documents.items() if k in eligible}

    if not documents:

        return []

    requested_pages = extract_requested_pages(query)[:MAX_VISUAL_SOURCES]
    figures = figure_labels(query)
    located = [(uid, page) for uid, doc in documents.items()
               for label, page in doc.get("figures", {}).items()
               if label in figures and (not requested_pages or page in requested_pages)]

    # Retrieve relevant chunks using existing Hybrid RAG.

    try:
        results = retrieve_hybrid(
            query=query, workspace_id=workspace_id, top_k=VISUAL_RETRIEVAL_TOP_K,
            use_reranking=True, expand_parents=False
        )
    except Exception:
        if not located and (not requested_pages or len(documents) != 1):
            raise
        # A page number in a single document is sufficient to locate the visual.
        results = []

    tables = table_labels(query)
    if tables and not figures:
        native = [{"document_id": r["document_id"], "page": r["page"], "filename": r["filename"],
                   "description": r.get("parent_text") or r["text"], "modality": "table",
                   "table_label": published_table(r)}
                  for r in results if r.get("document_id") in documents and published_table(r) in tables
                  and (not requested_pages or r["page"] in requested_pages)]
        if native:
            return native[:MAX_VISUAL_SOURCES]
        if not requested_pages:
            # Do not spend the research reserve on arbitrary pages for a missing table.
            return []
    by_page = {}
    matches = {}

    # ==========================================
    # Step 5: Identify candidate pages
    # ==========================================

    for result in results:

        document_id = result.get(
            "document_id"
        )

        page_number = result.get("page")

        # Ensure the document belongs to this workspace.

        if document_id not in documents:
            continue

        if not isinstance(page_number, int):
            continue

        if page_number < 1:
            continue

        page_key = (
            document_id,
            page_number
        )

        candidate = by_page.setdefault(page_key, {
            "document_id": document_id, "page": page_number, "modality": "text"
        })
        score = figure_match(result, figures)
        matches[page_key] = max(matches.get(page_key, 0), score)
        if result.get("modality") in {"image", "chart", "ocr"}:
            candidate["modality"] = result["modality"]
            # A text chunk may outrank the visual on the very same page.
            if (result.get("metadata") or {}).get("visual_analyzed"):
                description = result.get("parent_text") or result.get("text")
                if description and (score or "description" not in candidate):
                    candidate["description"] = description

    candidates = list(by_page.values())

    # ==========================================
    # Step 6: Prioritize explicitly requested pages
    # ==========================================

    if located:
        candidates = [by_page.get((uid, number), {"document_id": uid, "page": number,
                                                   "modality": "image"})
                      for uid, number in located]
    elif requested_pages:

        explicit_candidates = []

        # Prefer documents identified by retrieval.

        relevant_document_ids = list(
            dict.fromkeys(
                candidate["document_id"]
                for candidate in candidates
            )
        )

        # If retrieval found nothing and only one
        # document exists, use that document.

        if (
            not relevant_document_ids
            and len(documents) == 1
        ):

            relevant_document_ids = list(
                documents.keys()
            )

        for document_id in relevant_document_ids:

            for page_number in requested_pages:

                explicit_candidates.append(by_page.get((document_id, page_number), {
                    "document_id": document_id,
                    "page": page_number,
                    "modality": "image"
                }))

        candidates = explicit_candidates

    elif figures and any(matches.values()):
        # Analyze the caption page instead of unrelated top-ranked pages.
        best = max(matches.values())
        candidates = [by_page[key] for key, score in matches.items() if score == best]

    else:

        # Prefer pages containing indexed visual evidence.
        # Python's stable sort preserves retrieval ordering
        # within each priority group.

        candidates.sort(
            key=lambda candidate: (
                candidate["modality"]
                not in {"image", "chart", "ocr"}
            )
        )

    # ==========================================
    # Step 7: Render selected pages
    # ==========================================

    visual_sources = []

    for candidate in candidates:

        if len(visual_sources) >= MAX_VISUAL_SOURCES:
            break

        document_id = candidate["document_id"]

        document = documents[document_id]
        if candidate.get("description"):
            visual_sources.append({**candidate, "filename": document["filename"]})
            continue

        try:

            # Ingestion may have rendered the page before a provider failure.
            # Reuse that page on demand without altering the document or index.
            image_path = settings.IMAGES_DIR / owner.get() / document_id / f"page_{candidate['page']}_{RENDER_DPI}dpi.png"
            if not image_path.is_file():
                image_path = render_visual_page(
                    file_path=document["file_path"],
                    page_number=candidate["page"]
                )

            visual_sources.append({
                "image_path": str(image_path),
                "document_id": document_id,
                "filename": document["filename"],
                "page": candidate["page"],
                "modality": "image"
            })

        except Exception as error:

            logger.warning(
                "Unable to render document %s page %s: %s",
                document_id,
                candidate["page"],
                type(error).__name__
            )

    logger.info(
        "Selected %s visual sources",
        len(visual_sources)
    )

    if results and results[0].get("rerank_warning"):
        for source in visual_sources:
            source["rerank_warning"] = results[0]["rerank_warning"]
    return visual_sources
