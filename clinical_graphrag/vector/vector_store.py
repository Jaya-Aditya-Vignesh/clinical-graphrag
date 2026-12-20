"""
Clinical Vector Store.
Manages unstructured clinical notes with patient_id scoping,
pgvector compatibility, and semantic K-NN search.
"""

import math
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from clinical_graphrag.config import settings
from clinical_graphrag.schemas.vector_schema import (
    ClinicalChunk,
    VectorMetadata,
    VectorSearchResult,
    ClinicalDocumentType,
)
from clinical_graphrag.vector.embeddings import embedding_provider, ClinicalEmbeddingProvider
from clinical_graphrag.vector.chunker import clinical_chunker

logger = logging.getLogger(__name__)


def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Computes cosine similarity between two normalized vectors."""
    dot = sum(a * b for a, b in zip(vec1, vec2))
    return max(-1.0, min(1.0, dot))


class ClinicalVectorStore:
    """
    Vector store enforcing strict patient isolation.
    """

    def __init__(self, embedder: Optional[ClinicalEmbeddingProvider] = None):
        self.embedder = embedder or embedding_provider
        self.chunks: Dict[str, ClinicalChunk] = {}
        # Patient index: patient_id -> list of chunk_ids
        self.patient_index: Dict[str, List[str]] = {}
        self._seed_sample_notes()

    def add_chunk(self, chunk: ClinicalChunk) -> None:
        """Stores a chunk and computes embedding if missing."""
        if not chunk.embedding:
            chunk.embedding = self.embedder.embed_text(chunk.text)

        self.chunks[chunk.chunk_id] = chunk
        pid = chunk.metadata.patient_id
        if pid not in self.patient_index:
            self.patient_index[pid] = []
        if chunk.chunk_id not in self.patient_index[pid]:
            self.patient_index[pid].append(chunk.chunk_id)

    def add_chunks(self, chunks: List[ClinicalChunk]) -> None:
        for chk in chunks:
            self.add_chunk(chk)

    def search(
        self,
        query: str,
        patient_id: str,
        top_k: int = 5,
        document_type: Optional[ClinicalDocumentType] = None
    ) -> List[VectorSearchResult]:
        """
        K-NN semantic search strictly filtered by patient_id.
        """
        candidate_ids = self.patient_index.get(patient_id, [])
        if not candidate_ids:
            logger.info("No vector documents found for patient_id: %s", patient_id)
            return []

        query_vec = self.embedder.embed_text(query)
        scored_results: List[VectorSearchResult] = []

        for cid in candidate_ids:
            chunk = self.chunks[cid]
            if document_type and chunk.metadata.document_type != document_type:
                continue

            similarity = _cosine_similarity(query_vec, chunk.embedding)
            scored_results.append(
                VectorSearchResult(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    score=round(similarity, 4)
                )
            )

        # Sort descending by similarity score
        scored_results.sort(key=lambda x: x.score, reverse=True)
        return scored_results[:top_k]

    def _seed_sample_notes(self) -> None:
        """Seeds reference patient clinical notes for P-98765 and P-45101."""
        note_p98765 = (
            "CHIEF COMPLAINT: Follow-up of palpitations and recurring migraine headaches.\n\n"
            "HISTORY OF PRESENT ILLNESS:\n"
            "Patient P-98765 is a 45-year-old male with a history of Atrial Fibrillation (diagnosed Jan 2024) "
            "and active Peptic Ulcer Disease diagnosed via upper endoscopy. The patient reports intermittent "
            "palpitations and severe frontal headaches rated 7/10 on the visual analog scale. He denies current "
            "chest pain or dyspnea.\n\n"
            "CURRENT MEDICATIONS:\n"
            "Lisinopril 10 mg orally once daily for blood pressure control.\n\n"
            "ASSESSMENT AND PLAN:\n"
            "1. Atrial Fibrillation: Rate and rhythm control required. Strict caution: Anticoagulation with Warfarin "
            "or non-selective NSAID therapy is strictly contraindicated due to recent bleeding from active duodenal ulcer.\n"
            "2. Migraine: Avoid NSAIDs due to GI bleed risk. Evaluate triptans or non-pharmacologic measures.\n"
            "3. Renal function: Serum creatinine 1.2 mg/dL stable."
        )

        lab_p98765 = (
            "LABORATORY REPORT - Patient P-98765 (DOB: 1981-04-12, Gender: M, Blood Type: O+):\n"
            "Serum Creatinine: 1.2 mg/dL (Reference Range: 0.6 - 1.2 mg/dL, Normal)\n"
            "Blood Urea Nitrogen (BUN): 16 mg/dL (Reference Range: 7 - 20 mg/dL, Normal)\n"
            "eGFR: 74 mL/min/1.73m2 (Reference Range: > 60 mL/min, Normal)\n"
            "Serum Potassium: 4.3 mEq/L (Reference Range: 3.5 - 5.0 mEq/L, Normal)\n"
            "Hemoglobin: 13.8 g/dL (Reference Range: 13.5 - 17.5 g/dL, Normal)"
        )

        note_p45101 = (
            "PROGRESS NOTE - Patient P-45101:\n"
            "68-year-old female with stage 3 Chronic Kidney Disease and Essential Hypertension. "
            "Reports generalized fatigue and ankle edema. Takes Amlodipine 5mg daily. "
            "Recent labs reveal elevated creatinine 2.1 mg/dL and eGFR 28 mL/min. NSAID use prohibited."
        )

        chunks_p98765_note = clinical_chunker.chunk_document(
            document_text=note_p98765,
            patient_id="P-98765",
            document_type="progress_note",
            timestamp="2024-02-15T09:30:00"
        )
        chunks_p98765_lab = clinical_chunker.chunk_document(
            document_text=lab_p98765,
            patient_id="P-98765",
            document_type="lab_report",
            timestamp="2024-02-16T14:15:00"
        )
        chunks_p45101 = clinical_chunker.chunk_document(
            document_text=note_p45101,
            patient_id="P-45101",
            document_type="progress_note",
            timestamp="2024-01-20T11:00:00"
        )

        self.add_chunks(chunks_p98765_note)
        self.add_chunks(chunks_p98765_lab)
        self.add_chunks(chunks_p45101)


# PostgreSQL pgvector DDL blueprint
PGVECTOR_DDL = """
-- PostgreSQL pgvector table definition for production clinical vector storage
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS clinical_embeddings (
    chunk_id VARCHAR(64) PRIMARY KEY,
    patient_id VARCHAR(64) NOT NULL,
    document_type VARCHAR(64) NOT NULL,
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    content TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_clinical_patient_id ON clinical_embeddings(patient_id);
CREATE INDEX IF NOT EXISTS idx_clinical_doc_type ON clinical_embeddings(document_type);
CREATE INDEX IF NOT EXISTS idx_clinical_vector_cosine ON clinical_embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
"""


vector_store = ClinicalVectorStore()
