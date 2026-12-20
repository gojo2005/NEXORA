"""
This file coordinates document management operations for NEXORA.
It manages PDF ingestion, duplicate detection, vector storage,
document persistence and workspace cache invalidation.
"""

import sqlite3
import pymupdf

from app.config import settings
from app.ingestion.image_processor import pdf_lock

from pathlib import Path
from threading import RLock
from uuid import uuid4

from app.storage.workspace import WorkspaceRepository
from app.storage.document import DocumentRepository

from app.storage.file_storage import (
    save_pdf,
    calculate_file_hash,
    delete_document_files
)

from app.ingestion.pipeline import ingest_pdf, IndexUnavailable

from app.rag.vector_store import delete_document

from app.services.cache import ResearchCacheService

from app.utils.logger import get_logger


logger = get_logger(__name__)

# Serialize document mutations in the local application
_document_lock = RLock()


class DocumentService:
    """Coordinate document upload and deletion operations."""

    def __init__(self):

        self.repository = DocumentRepository()

        self.workspace_repository = WorkspaceRepository()

        self.cache_service = ResearchCacheService()

    # ==========================================
    # Workspace Cache Invalidation
    # ==========================================

    def _invalidate_cache(
        self,
        workspace_id: str
    ) -> None:
        """Invalidate cached research after document changes."""

        try:

            self.cache_service.invalidate_workspace(
                workspace_id
            )

        except Exception:

            logger.error(
                "Workspace cache invalidation failed: %s",
                workspace_id
            )

    # ==========================================
    # Document Upload
    # ==========================================

    def upload(
        self,
        content: bytes,
        filename: str,
        workspace_id: str,
        enable_ocr: bool = True,
        enable_vision: bool = True
    ) -> dict:
        """Save and process an uploaded PDF."""

        with _document_lock:

            workspace = self.workspace_repository.get_by_id(
                workspace_id
            )

            if workspace is None:
                raise LookupError("Workspace not found.")

            # Keep only the original filename
            filename = Path(
                filename.replace("\\", "/")
            ).name

            if not filename.lower().endswith(".pdf"):
                raise ValueError("Only PDF files are supported.")

            if not content.startswith(b"%PDF-") or len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024**2:
                raise ValueError("Expected a PDF within the upload size limit.")
            try:
                with pdf_lock, pymupdf.open(stream=content, filetype="pdf") as pdf:
                    if not pdf.is_pdf or pdf.needs_pass or pdf.is_encrypted:
                        raise ValueError("A readable, unencrypted PDF is required.")
                    if not 1 <= len(pdf) <= settings.MAX_PDF_PAGES:
                        raise ValueError(f"Expected 1 to {settings.MAX_PDF_PAGES} PDF pages.")
            except (pymupdf.FileDataError, RuntimeError) as exc:
                raise ValueError("Invalid or damaged PDF.") from exc

            file_hash = calculate_file_hash(content)

            duplicate = self.repository.find_duplicate(
                workspace_id=workspace_id,
                file_hash=file_hash
            )

            if duplicate is not None:

                return {
                    "document": duplicate,
                    "duplicate": True,
                    "message": (
                        "An identical document already exists "
                        "in this workspace."
                    )
                }

            # Avoid storing a new PDF or spending vision quota when indexing is disabled.
            if not settings.PINECONE_API_KEY.get_secret_value().strip():
                raise IndexUnavailable("Pinecone is not configured.")

            document_id = str(uuid4())

            file_path = save_pdf(
                content=content,
                document_id=document_id
            )

            try:

                self.repository.create(
                    document_id=document_id,
                    workspace_id=workspace_id,
                    filename=filename,
                    file_hash=file_hash,
                    file_path=str(file_path)
                )

            except sqlite3.IntegrityError:

                delete_document_files(document_id)

                raise

            try:

                ingestion_result = ingest_pdf(
                    file_path=file_path,
                    document_id=document_id,
                    workspace_id=workspace_id,
                    filename=filename,
                    enable_ocr=enable_ocr,
                    enable_vision=enable_vision
                )

                document = self.repository.update_status(
                    document_id=document_id,
                    status=ingestion_result["status"],
                    ingestion_result=ingestion_result
                )

                # Phase 8: Invalidate outdated research cache
                self._invalidate_cache(workspace_id)

                return {
                    "document": document,
                    "duplicate": False,
                    "message": "Document ingestion finished."
                }

            except Exception as error:

                logger.error(
                    "Document ingestion failed"
                )

                document = self.repository.update_status(
                    document_id=document_id,
                    status="failed",
                    ingestion_result={
                        "error": type(error).__name__,
                        "message": (
                            "Indexing failed. Check Pinecone configuration and inference availability."
                            if isinstance(error, IndexUnavailable) else
                            "PDF processing failed. Check document limits, readable text and vision availability."
                        )
                    }
                )

                # Document metadata has changed
                self._invalidate_cache(workspace_id)

                return {
                    "document": document,
                    "duplicate": False,
                    "message": "Document ingestion failed."
                }

    # ==========================================
    # List Documents
    # ==========================================

    def list_documents(
        self,
        workspace_id: str
    ) -> list[dict]:
        """Retrieve all documents in a workspace."""

        workspace = self.workspace_repository.get_by_id(
            workspace_id
        )

        if workspace is None:
            raise LookupError("Workspace not found.")

        return self.repository.list_documents(
            workspace_id
        )

    # ==========================================
    # Delete Document
    # ==========================================

    def delete(
        self,
        document_id: str
    ) -> None:
        """Delete document vectors, assets and database record."""

        with _document_lock:

            document = self.repository.get_by_id(
                document_id
            )

            if document is None:
                raise LookupError("Document not found.")

            workspace_id = document["workspace_id"]

            # Remove searchable vector records
            if document["status"] != "failed" or document["ingestion_result"].get("error") == "IndexUnavailable":
                delete_document(workspace_id=workspace_id, document_id=document_id)

            # Remove original PDF and extracted assets
            delete_document_files(document_id)

            # Remove persistent metadata
            self.repository.delete(document_id)

            # Phase 8: Invalidate outdated research cache
            self._invalidate_cache(workspace_id)
