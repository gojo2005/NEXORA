"""
This file coordinates complete PDF parsing for NEXORA.
It detects and extracts text, tables, images and scanned content,
then combines them into standardized document elements.
"""

from hashlib import file_digest
from pathlib import Path

import pymupdf

from app.ingestion.metadata import (
    DocumentElement,
    ParsedDocument
)

from app.ingestion.text_processor import (
    extract_text_elements
)

from app.ingestion.table_processor import (
    extract_table_elements
)

from app.ingestion.image_processor import (
    raster_regions, pdf_lock,
    render_page_image,
    has_vector_graphics
)

from app.config import settings

from app.services.vision import DocumentVisionLimit, describe_image, vision_failure_reason
from app.utils.logger import get_logger


logger = get_logger(__name__)

MIN_NATIVE_TEXT_LENGTH = 40


def parse_pdf(
    file_path: Path,
    document_id: str,
    workspace_id: str,
    filename: str,
    enable_ocr: bool = True,
    enable_vision: bool = True
) -> ParsedDocument:
    """Extract multimodal content from a PDF document."""

    if not file_path.exists():

        raise FileNotFoundError(
            "PDF file does not exist."
        )

    elements = []
    warnings = []

    descriptions: dict[tuple[bytes, bool], str | None] = {}
    exhausted = not min(settings.MAX_INGESTION_VISION_CALLS, settings.MAX_VISION_CALLS)

    with pdf_lock, pymupdf.open(str(file_path)) as pdf:

        if not pdf.is_pdf:

            raise ValueError(
                "The uploaded file is not a valid PDF."
            )

        if pdf.needs_pass:

            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        total_pages = len(pdf)

        if total_pages == 0:

            raise ValueError(
                "The PDF contains no pages."
            )

        if total_pages > settings.MAX_PDF_PAGES:

            raise ValueError(
                f"PDF exceeds the {settings.MAX_PDF_PAGES}-page limit."
            )

        for page in pdf:

            page_number = page.number + 1

            logger.info(
                "Processing page %s of %s",
                page_number,
                total_pages
            )

            # ======================================
            # Step 1: Extract structured tables
            # ======================================

            pymupdf.TOOLS.store_shrink(100)
            regions = raster_regions(page)
            if len(page.get_text("text")) > 50000 or len(page.get_bboxlog()) > 12000:
                raise ValueError("PDF page exceeds processing budget.")
            try:

                table_elements = extract_table_elements(
                    page=page,
                    document_id=document_id,
                    workspace_id=workspace_id,
                    filename=filename
                )

            except Exception as error:

                table_elements = []

                warnings.append(
                    f"Table extraction failed on page "
                    f"{page_number}: {type(error).__name__}"
                )

            elements.extend(table_elements)

            table_regions = [
                element.bbox
                for element in table_elements
                if element.bbox is not None
            ]

            # ======================================
            # Step 2: Extract native text
            # ======================================

            text_elements = extract_text_elements(
                page=page,
                document_id=document_id,
                workspace_id=workspace_id,
                filename=filename,
                excluded_regions=table_regions + [
                    t.metadata["caption_bbox"] for t in table_elements if "caption_bbox" in t.metadata
                ]
            )

            elements.extend(text_elements)

            if len(elements) > 1500:
                raise ValueError("Too many PDF elements.")
            native_length = sum(len(e.text.strip()) for e in text_elements)
            vector = has_vector_graphics(page, table_regions)
            scanned = bool(regions and native_length < MIN_NATIVE_TEXT_LENGTH and not table_elements)
            if not (regions or vector):
                continue
            ocr = scanned and enable_ocr
            if not (ocr or enable_vision):
                warnings.append(f"Page {page_number} visuals skipped by upload settings.")
                continue
            if exhausted:
                warnings.append(f"Page {page_number} skipped at the upload vision limit.")
                continue
            # One bounded page captures inline images, labels and vector paths together.
            element = DocumentElement(
                document_id=document_id, workspace_id=workspace_id, filename=filename,
                page=page_number, modality="ocr" if ocr else "image", text="",
                metadata={"visual_analyzed": False, "raster_count": len(regions),
                          "vector_graphics": vector, "scanned": scanned},
            )
            elements.append(element)
            try:
                asset = render_page_image(page, document_id, dpi=150)
                element.asset_path = str(asset)
                with asset.open("rb") as stream:
                    key = (file_digest(stream, "sha256").digest(), ocr)
                if key not in descriptions:
                    descriptions[key] = None
                    descriptions[key] = describe_image(asset, document_id=document_id, ocr=ocr, ingestion=True)
                if not descriptions[key]:
                    raise ValueError("Missing vision result.")
                element.text = descriptions[key]
                element.metadata["visual_analyzed"] = True
            except Exception as error:
                exhausted = isinstance(error, DocumentVisionLimit)
                warnings.append(
                    f"Vision unavailable on page {page_number}. {vision_failure_reason(error)}"
                )
        pymupdf.TOOLS.store_shrink(100)

    logger.info(
        "PDF parsing completed with %s elements",
        len(elements)
    )

    return ParsedDocument(
        document_id=document_id,
        workspace_id=workspace_id,
        filename=filename,
        total_pages=total_pages,
        elements=elements,
        warnings=warnings
    )
