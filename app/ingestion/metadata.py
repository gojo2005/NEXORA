"""
This file defines the standardized document elements used by NEXORA.
It ensures that extracted text, tables, images and OCR content
share a consistent structure for indexing and source attribution.
"""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


# Supported document content types
Modality = Literal[
    "text",
    "table",
    "image",
    "chart",
    "ocr"
]


class DocumentElement(BaseModel):
    """Represent an extracted element from a document."""

    element_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    document_id: str

    workspace_id: str

    filename: str

    page: int = Field(ge=1)

    modality: Modality

    # Searchable textual representation
    text: str

    # Optional heading associated with the element
    section: str = ""

    # Path to an original image or table
    asset_path: str | None = None

    # Bounding box: x0, y0, x1, y1
    bbox: tuple[
        float, float, float, float
    ] | None = None

    # Additional modality-specific information
    metadata: dict = Field(
        default_factory=dict
    )


class ParsedDocument(BaseModel):
    """Represent a completely parsed PDF document."""

    document_id: str

    workspace_id: str

    filename: str

    total_pages: int = Field(ge=1)

    elements: list[DocumentElement] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )