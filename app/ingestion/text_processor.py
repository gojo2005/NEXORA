"""
This file implements text extraction and cleaning for NEXORA.
It preserves PDF text blocks and section information while
removing unnecessary formatting before document indexing.
"""

import re

import pymupdf

from app.ingestion.metadata import DocumentElement


def clean_text(text: str) -> str:
    """Normalize extracted text while preserving paragraphs."""

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Normalize repeated horizontal whitespace
    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # Reduce excessive blank lines
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


def is_heading(
    text: str,
    font_size: float,
    average_font_size: float
) -> bool:
    """Identify possible headings using layout heuristics."""

    text = text.strip()

    if not text:
        return False

    if len(text) > 150:
        return False

    # Larger text is often used for section headings
    if font_size >= average_font_size * 1.2:
        return True

    return False


def extract_text_elements(
    page: pymupdf.Page,
    document_id: str,
    workspace_id: str,
    filename: str,
    excluded_regions: list[
        tuple[float, float, float, float]
    ] | None = None
) -> list[DocumentElement]:
    """Extract structured text blocks from a PDF page."""

    page_data = page.get_text(
        "dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES,
        sort=True
    )

    blocks = page_data.get("blocks", [])

    font_sizes = []

    # Collect font sizes to estimate normal body text
    for block in blocks:

        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):

            for span in line.get("spans", []):

                if span.get("text", "").strip():

                    font_sizes.append(
                        span.get("size", 10)
                    )

    average_font_size = (
        sum(font_sizes) / len(font_sizes)
        if font_sizes
        else 10
    )

    elements = []

    current_section = ""

    regions = [
        pymupdf.Rect(region)
        for region in (excluded_regions or [])
    ]

    for block in blocks:

        # Type 0 represents text blocks
        if block.get("type") != 0:
            continue

        block_rect = pymupdf.Rect(
            block["bbox"]
        )

        lines = []
        block_font_sizes = []

        for line in block.get("lines", []):

            line_rect = pymupdf.Rect(
                line["bbox"]
            )

            line_area = line_rect.get_area()

            # Skip text lines already captured by tables
            if line_area > 0 and any(
                (line_rect & region).get_area()
                / line_area >= 0.5
                for region in regions
            ):
                continue

            spans = line.get("spans", [])

            line_text = "".join(
                span.get("text", "")
                for span in spans
            )

            lines.append(line_text)

            block_font_sizes.extend(
                span.get("size", 10)
                for span in spans
            )

        text = clean_text(
            "\n".join(lines)
        )

        if not text:
            continue

        font_size = (
            max(block_font_sizes)
            if block_font_sizes
            else average_font_size
        )

        heading = is_heading(
            text,
            font_size,
            average_font_size
        )

        if heading:
            current_section = text

        elements.append(
            DocumentElement(
                document_id=document_id,
                workspace_id=workspace_id,
                filename=filename,

                # PyMuPDF page numbers start from zero
                page=page.number + 1,

                modality="text",
                text=text,
                section=current_section,

                bbox=tuple(block_rect),

                metadata={
                    "font_size": font_size,
                    "is_heading": heading
                }
            )
        )

    return elements