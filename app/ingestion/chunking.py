"""
This file implements modality-aware chunking for NEXORA.
It creates searchable child chunks with larger parent contexts
while preserving table structure and original visual references.
"""

from collections.abc import Iterator
from uuid import uuid4

from app.config import settings
from app.ingestion.metadata import DocumentElement

MAX_DOCUMENT_CHUNKS = 512


def split_text(
    text: str,
    chunk_size: int,
    overlap: int
) -> Iterator[str]:
    """Yield one segment at a time so the document budget can stop splitting early."""

    text = text.strip()

    if not text:
        return

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Invalid chunk overlap."
        )

    start = 0

    while start < len(text):

        end = min(
            start + chunk_size,
            len(text)
        )

        if end < len(text):

            # Prefer boundaries near the end of a chunk
            minimum_boundary = (
                start + chunk_size // 2
            )

            for separator in (
                "\n\n",
                "\n",
                ". ",
                " "
            ):

                boundary = text.rfind(
                    separator,
                    minimum_boundary,
                    end
                )

                if boundary != -1:

                    end = (
                        boundary + len(separator)
                    )

                    break

        chunk = text[start:end].strip()

        if chunk:
            yield chunk

        if end >= len(text):
            break

        # Ensure forward progress
        start = max(
            start + 1,
            end - overlap
        )


def create_chunk(
    element: DocumentElement,
    text: str,
    parent_id: str,
    parent_text: str
) -> dict:
    """Create a standardized Pinecone-compatible chunk."""

    return {
        "text": text,

        "element_id": element.element_id,
        "document_id": element.document_id,
        "workspace_id": element.workspace_id,

        "filename": element.filename,
        "page": element.page,
        "modality": element.modality,

        "section": element.section,
        "asset_path": element.asset_path,

        "parent_id": parent_id,
        "parent_text": parent_text,

        "bbox": (
            list(element.bbox)
            if element.bbox
            else None
        ),

        "metadata": element.metadata
    }


def chunk_table(
    element: DocumentElement
) -> list[dict]:
    """Split large Markdown tables without breaking rows."""

    lines = element.text.splitlines()

    table_start = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip().startswith("|")
        ),
        None
    )

    # Small or non-standard tables can remain intact
    if (
        len(element.text) <= settings.CHUNK_SIZE
        or table_start is None
    ):

        return [
            create_chunk(
                element=element,
                text=element.text,
                parent_id=element.element_id,
                parent_text=element.text
            )
        ]

    # Preserve table heading and column headers
    header_end = min(
        table_start + 2,
        len(lines)
    )

    header = "\n".join(
        lines[:header_end]
    )

    rows = [row for row in lines[header_end:] if row.strip()]
    if not rows:
        return [create_chunk(element, element.text, element.element_id, element.text)]

    chunks = []
    current_rows = []

    for row in rows:

        candidate = "\n".join(
            [header, *current_rows, row]
        )

        if (
            len(candidate) > settings.CHUNK_SIZE
            and current_rows
        ):

            chunks.append(
                create_chunk(
                    element=element,
                    text="\n".join(
                        [header, *current_rows]
                    ),
                    parent_id=element.element_id,
                    parent_text=element.text
                )
            )

            current_rows = []

        current_rows.append(row)

    if current_rows:

        chunks.append(
            create_chunk(
                element=element,
                text="\n".join(
                    [header, *current_rows]
                ),
                parent_id=element.element_id,
                parent_text=element.text
            )
        )

    return chunks


def chunk_document_elements(
    elements: list[DocumentElement]
) -> list[dict]:
    """Convert parsed document elements into retrieval chunks."""

    chunks = []

    child_size = settings.CHUNK_SIZE

    parent_size = child_size * 2

    for element in elements:

        if not element.text.strip():
            continue

        # Do not index placeholder visual descriptions
        if (
            element.modality in ("image", "chart")
            and not element.metadata.get(
                "visual_analyzed",
                False
            )
        ):
            continue

        # Preserve table rows and original table context
        if element.modality == "table":

            chunks.extend(
                chunk_table(element)
            )
            if len(chunks) > MAX_DOCUMENT_CHUNKS:
                raise ValueError(f"PDF exceeds the {MAX_DOCUMENT_CHUNKS}-chunk indexing limit.")

            continue

        # Create larger parent contexts
        parents = split_text(
            text=element.text,
            chunk_size=parent_size,
            overlap=settings.CHUNK_OVERLAP
        )

        for parent_text in parents:

            parent_id = str(uuid4())

            # Create smaller searchable child chunks
            children = split_text(
                text=parent_text,
                chunk_size=child_size,
                overlap=settings.CHUNK_OVERLAP
            )

            for child_text in children:

                if len(chunks) >= MAX_DOCUMENT_CHUNKS:
                    raise ValueError(f"PDF exceeds the {MAX_DOCUMENT_CHUNKS}-chunk indexing limit.")
                chunks.append(
                    create_chunk(
                        element=element,
                        text=child_text,
                        parent_id=parent_id,
                        parent_text=parent_text
                    )
                )

    return chunks
