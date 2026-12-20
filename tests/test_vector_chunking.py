"""
Test Vector Database & Embedding Metadata.
Verifies chunking window (512-1024 tokens, 100 overlap) and strict patient_id isolation.
"""

import pytest
from clinical_graphrag.vector.chunker import clinical_chunker
from clinical_graphrag.vector.vector_store import vector_store


def test_chunker_window_and_overlap():
    # Verify configured tokens
    assert clinical_chunker.chunk_size >= 512
    assert clinical_chunker.chunk_size <= 1024
    assert clinical_chunker.chunk_overlap == 100

    sample_doc = (
        "CHIEF COMPLAINT: Patient evaluation.\n\n"
        "HISTORY OF PRESENT ILLNESS:\n"
        + "Patient reports persistent migraine headaches and intermittent palpitations. " * 30
        + "\n\nASSESSMENT AND PLAN:\n"
        + "Monitor renal profile and avoid nephrotoxic agents. " * 20
    )

    chunks = clinical_chunker.chunk_document(
        document_text=sample_doc,
        patient_id="P-98765",
        document_type="progress_note"
    )

    assert len(chunks) >= 1
    for chk in chunks:
        assert chk.metadata.patient_id == "P-98765"
        assert chk.metadata.document_type == "progress_note"
        assert chk.metadata.timestamp is not None


def test_patient_id_vector_isolation():
    # Searching for P-98765 must only return chunks for P-98765
    results = vector_store.search(query="migraine palpitations", patient_id="P-98765", top_k=5)
    assert len(results) > 0
    for r in results:
        assert r.metadata.patient_id == "P-98765"

    # Searching for non-existent patient returns empty list
    empty_results = vector_store.search(query="migraine", patient_id="P-NONEXISTENT-999")
    assert len(empty_results) == 0
