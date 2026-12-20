"""
This file implements parent-child context retrieval for NEXORA.
It expands highly ranked child chunks into their larger parent
contexts while avoiding repeated evidence from the same parent.
"""

from app.utils.logger import get_logger


logger = get_logger(__name__)


def expand_parent_context(
    documents: list[dict]
) -> list[dict]:
    """Expand retrieved child chunks into parent contexts."""

    expanded_documents = {}

    for document in documents:

        chunk_id = document["chunk_id"]

        parent_id = (
            document.get("parent_id")
            or chunk_id
        )

        # Scope parent identifiers to their source document
        parent_key = (
            document.get("workspace_id", ""),
            document.get("document_id", ""),
            parent_id
        )

        # Use parent content when available
        parent_text = (
            document.get("parent_text")
            or document["text"]
        )

        # Merge children belonging to the same parent
        if parent_key in expanded_documents:

            existing = expanded_documents[parent_key]

            existing["matched_chunk_ids"].append(
                chunk_id
            )

            existing["matched_child_texts"].append(
                document["text"]
            )

            continue

        expanded_documents[parent_key] = {
            **document,

            # Preserve the original retrieved child
            "child_text": document["text"],

            # Expanded context for answer generation
            "text": parent_text,

            "parent_id": parent_id,

            "matched_chunk_ids": [
                chunk_id
            ],

            "matched_child_texts": [
                document["text"]
            ],

            "context_expanded": (
                parent_text != document["text"]
            )
        }

    results = list(
        expanded_documents.values()
    )

    logger.info(
        "Expanded %s child chunks into %s contexts",
        len(documents),
        len(results)
    )

    return results
