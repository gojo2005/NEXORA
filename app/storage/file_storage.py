"""
This file manages original document storage for NEXORA.
It saves uploaded PDFs safely, calculates content fingerprints,
and removes document-specific files when cleanup is required.
"""

import hashlib
import shutil

from pathlib import Path
from uuid import UUID

from app.config import settings
from app.storage.database import owner


def validate_document_id(document_id: str) -> str:
    """Ensure that document IDs are valid UUIDs."""

    return str(UUID(document_id))


def calculate_file_hash(content: bytes) -> str:
    """Generate a SHA-256 fingerprint of file content."""

    return hashlib.sha256(content).hexdigest()


def save_pdf(
    content: bytes,
    document_id: str
) -> Path:
    """Save an uploaded PDF in its dedicated directory."""

    document_id = validate_document_id(document_id)

    if not content:
        raise ValueError("Uploaded file is empty.")

    maximum_size = (
        settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    )

    if len(content) > maximum_size:
        raise ValueError(
            "Uploaded file exceeds the maximum size limit."
        )

    # Check the PDF signature
    if b"%PDF-" not in content[:1024]:
        raise ValueError("Invalid PDF file.")

    directory = (
        settings.DOCUMENTS_DIR / owner.get() / document_id
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = directory / "original.pdf"

    temporary_path = directory / "original.tmp"

    temporary_path.write_bytes(content)

    temporary_path.replace(file_path)

    return file_path


def delete_document_files(
    document_id: str
) -> None:
    """Remove original PDF and extracted document assets."""

    document_id = validate_document_id(document_id)

    directories = [
        settings.DOCUMENTS_DIR / owner.get() / document_id,
        settings.IMAGES_DIR / owner.get() / document_id,
        settings.TABLES_DIR / owner.get() / document_id
    ]

    for directory in directories:

        if directory.exists():

            shutil.rmtree(directory)
