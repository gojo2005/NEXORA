"""
This file performs integration testing of the NEXORA retrieval engine.
It indexes a small controlled corpus and verifies dense retrieval,
BM25, RRF, cross-encoder reranking and workspace isolation.
"""

from uuid import uuid4
from time import perf_counter

from app.rag.vector_store import (
    add_documents,
    delete_workspace_vectors
)

from app.rag.dense_retriever import retrieve_dense
from app.rag.sparse_retriever import retrieve_sparse
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.hybrid_retriever import retrieve_hybrid


def test_complete_retrieval_pipeline(direct_index):
    """Verify the complete retrieval pipeline."""

    workspace_id = f"test-{uuid4()}"
    other_workspace_id = f"test-{uuid4()}"

    documents = [
        {
            "text": (
                "Transformers use self-attention "
                "to model relationships between tokens."
            ),
            "document_id": "transformer-001",
            "filename": "transformers.pdf",
            "page": 1,
            "modality": "text",
            "parent_id": "parent-001",
            "parent_text": (
                "The Transformer architecture uses "
                "self-attention to model relationships "
                "between tokens. It enables contextual "
                "representation learning and parallel "
                "processing during training."
            )
        },
        {
            "text": (
                "Multi-head attention allows a model "
                "to attend to different representation "
                "subspaces."
            ),
            "document_id": "transformer-001",
            "filename": "transformers.pdf",
            "page": 2,
            "modality": "text"
        },
        {
            "text": (
                "BM25 is a lexical information retrieval "
                "algorithm based on term frequency and "
                "inverse document frequency."
            ),
            "document_id": "rag-001",
            "filename": "retrieval.pdf",
            "page": 1,
            "modality": "text"
        },
        {
            "text": (
                "Pinecone is a vector database used for "
                "semantic similarity search."
            ),
            "document_id": "rag-001",
            "filename": "retrieval.pdf",
            "page": 2,
            "modality": "text"
        },
        {
            "text": (
                "Cricket is a sport played between "
                "two teams of eleven players."
            ),
            "document_id": "sports-001",
            "filename": "sports.pdf",
            "page": 1,
            "modality": "text"
        }
    ]

    try:

        print("\nIndexing sample documents...")

        start = perf_counter()

        ids = add_documents(
            documents=documents,
            workspace_id=workspace_id
        )

        assert len(ids) == len(documents)

        print(
            f"Indexed {len(ids)} chunks in "
            f"{perf_counter() - start:.2f} seconds"
        )

        # Insert a document into another workspace
        add_documents(
            documents=[
                {
                    "text": (
                        "Private workspace document "
                        "about transformer self-attention."
                    ),
                    "document_id": "private-001",
                    "filename": "private.pdf",
                    "page": 1
                }
            ],
            workspace_id=other_workspace_id
        )

        query = "What is self-attention in Transformers?"

        # Test dense retrieval
        dense = retrieve_dense(
            query,
            workspace_id,
            top_k=3
        )

        assert dense

        print("\nDense retrieval:")

        for result in dense:

            print(
                result["dense_rank"],
                result["filename"],
                result["dense_score"]
            )

        # Test sparse retrieval
        sparse = retrieve_sparse(
            query,
            workspace_id,
            top_k=3
        )

        assert sparse

        print("\nSparse retrieval:")

        for result in sparse:

            print(
                result["sparse_rank"],
                result["filename"],
                result["sparse_score"]
            )

        # Test RRF
        fused = reciprocal_rank_fusion(
            dense,
            sparse
        )

        assert fused

        assert len({
            item["chunk_id"]
            for item in fused
        }) == len(fused)

        print("\nRRF results:")

        for result in fused:

            print(
                result["rrf_rank"],
                result["filename"],
                result["rrf_score"]
            )

        # Test the complete hybrid pipeline
        hybrid = retrieve_hybrid(
            query=query,
            workspace_id=workspace_id,
            top_k=3
        )

        assert hybrid

        print("\nFinal hybrid results:")

        for result in hybrid:

            print(
                "\nFilename:",
                result["filename"]
            )

            print(
                "Rerank score:",
                result["rerank_score"]
            )

            print(
                "Expanded context:",
                result["context_expanded"]
            )

            print(
                "Text:",
                result["text"]
            )

        # Verify that all retrieved documents belong
        # to the correct workspace
        for result in dense + sparse + fused + hybrid:

            assert (
                result["workspace_id"]
                == workspace_id
            )

            assert (
                result["document_id"]
                != "private-001"
            )

        # Verify relevant evidence was retrieved
        assert any(
            result["document_id"] == "transformer-001"
            for result in hybrid
        )

        # Verify parent context expansion
        assert any(
            result["context_expanded"]
            for result in hybrid
        )

        print(
            "\nNEXORA retrieval integration test passed!"
        )

    finally:

        # Remove only the temporary test workspaces
        delete_workspace_vectors(workspace_id)

        delete_workspace_vectors(
            other_workspace_id
        )