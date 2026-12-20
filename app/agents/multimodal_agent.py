"""
This file implements the Multimodal Research Agent of NEXORA.
It analyzes relevant document images using the existing vision
service and converts visual descriptions into research evidence.
"""

from pathlib import Path
from time import perf_counter

from app.agents.models import (
    MAX_EVIDENCE_CONTENT,
    ResearchTask,
    ResearchEvidence,
    AgentResult
)

from app.services.vision import describe_image

from app.utils.logger import get_logger


logger = get_logger(__name__)

MAX_VISUAL_EVIDENCE = 3

MAX_DESCRIPTION_LENGTH = MAX_EVIDENCE_CONTENT


def run_multimodal_agent(
    task: ResearchTask,
    visual_sources: list[dict]
) -> AgentResult:
    """Execute a delegated visual research task."""

    start_time = perf_counter()

    evidence = []
    errors = []
    warnings = list(dict.fromkeys(s["rerank_warning"] for s in visual_sources if s.get("rerank_warning")))
    seen_images = set()

    logger.info(
        "Multimodal Research Agent started: %s",
        task.task_id
    )

    # ==========================================
    # Step 1: Validate available visual sources
    # ==========================================

    if not visual_sources:

        errors.append(
            "No relevant visual sources available."
        )

    # ==========================================
    # Step 2: Process selected document images
    # ==========================================

    for source in visual_sources:

        if len(evidence) >= MAX_VISUAL_EVIDENCE:
            break

        try:

            description = source.get("description")
            if not description:
                image_path = Path(source.get("image_path") or "")
                if not image_path.is_file():
                    errors.append("Visual source file not found.")
                    continue
                image_key = str(image_path.resolve())
                if image_key in seen_images:
                    continue
                seen_images.add(image_key)
                description = describe_image(image_path, document_id=source.get("document_id"))

            if (
                not isinstance(description, str)
                or not description.strip()
            ):

                errors.append(
                    "Vision service returned no description."
                )

                continue

            # ==========================================
            # Step 5: Preserve document metadata
            # ==========================================

            filename = (
                source.get("filename")
                or "Uploaded document"
            )

            page = source.get("page")

            modality = source.get(
                "modality", "image"
            )
            excerpt = modality == "table" and len(description) > MAX_DESCRIPTION_LENGTH
            if excerpt:
                description = description[:MAX_DESCRIPTION_LENGTH].rpartition("\n")[0]

            source_type = (
                modality
                if modality in {"chart", "ocr", "table"}
                else "image"
            )

            # ==========================================
            # Step 6: Create visual evidence
            # ==========================================

            evidence.append(

                ResearchEvidence(
                    source_type=source_type,
                    title=filename if modality == "table" else f"Visual evidence from {filename}",
                    content=description[
                        :MAX_DESCRIPTION_LENGTH
                    ],
                    document_id=source.get(
                        "document_id"
                    ),
                    filename=filename,
                    page=page,
                    metadata={
                        "task_id": task.task_id,
                        "modality": modality,
                        "table_label": source.get("table_label"),
                        "table_excerpt": excerpt,
                        "analysis_type": (
                            "native_table" if modality == "table" else "visual_description"
                        ),
                        "from_index": bool(source.get("description"))
                    }
                )
            )

        except Exception as error:

            logger.warning(
                "Visual analysis failed: %s",
                type(error).__name__
            )

            errors.append(
                "Document vision call limit reached." if type(error).__name__ == "DocumentVisionLimit"
                else f"Vision provider unavailable ({type(error).__name__})."
            )

    # ==========================================
    # Step 7: Determine execution status
    # ==========================================

    if not evidence:

        status = "failed"

        if not errors:
            errors.append(
                "No visual evidence collected."
            )

    elif errors:

        status = "partial"

    else:

        status = "completed"

    elapsed_time = perf_counter() - start_time

    logger.info(
        "Multimodal Agent collected %s sources "
        "in %.3f seconds",
        len(evidence),
        elapsed_time
    )

    return AgentResult(
        task_id=task.task_id,
        agent="multimodal",
        query=task.query,
        status=status,
        evidence=evidence,
        summary=(
            f"Collected {len(evidence)} "
            "visual evidence sources."
        ),
        errors=errors,
        warnings=warnings,
        execution_time_seconds=round(
            elapsed_time, 3
        )
    )
