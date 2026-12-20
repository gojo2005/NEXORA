"""
This file extracts and stores visual content from NEXORA PDFs.
It locates embedded images and renders relevant pages so
multimodal agents can analyze their original visual evidence.
"""

from pathlib import Path
from threading import RLock

import pymupdf

from app.config import settings
from app.storage.database import owner

pdf_lock = RLock()


def raster_regions(page: pymupdf.Page) -> list[tuple]:
    """Locate raster and inline figures without decoding original image streams."""
    images = page.get_image_info()
    if sum(i["width"] * i["height"] for i in images) > 16_000_000:
        raise ValueError("Page exceeds the decoded image budget.")
    return [tuple(i["bbox"]) for i in images if max(i["width"], i["height"]) >= 100]


def render_page_image(
    page: pymupdf.Page,
    document_id: str,
    dpi: int = 150
) -> Path:
    """Render a complete PDF page as a reusable image."""

    output_directory = (
        settings.IMAGES_DIR / owner.get() / document_id
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    image_path = (
        output_directory
        / f"page_{page.number + 1}_{dpi}dpi.png"
    )

    # Reuse an existing rendered page
    if image_path.exists():
        return image_path

    pixmap = page_pixmap(page, dpi)

    pixmap.save(str(image_path))

    return image_path


def page_pixmap(page: pymupdf.Page, dpi: int) -> pymupdf.Pixmap:
    """Bound the longest edge even on poster-sized PDF pages."""
    scale = min(dpi / 72, 1600 / max(page.rect.width, page.rect.height, 1))
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)


def has_vector_graphics(page: pymupdf.Page, table_regions=()) -> bool:
    """Look for diagram paths outside tables, including multi-segment paths."""
    tables = [pymupdf.Rect(box) + (-2, -2, 2, 2) for box in table_regions]
    bounds = pymupdf.Rect()
    segments = 0
    for drawing in page.get_drawings():
        rect = drawing["rect"] + (-0.5, -0.5, 0.5, 0.5)
        if any(table.contains(rect) for table in tables):
            continue
        if max(rect.width, rect.height) < 5:
            continue
        bounds |= rect
        segments += len(drawing["items"])
        if segments >= 3 and bounds.width >= 40 and bounds.height >= 25:
            return True
    return False
