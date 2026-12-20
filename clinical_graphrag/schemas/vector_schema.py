"""
Vector Database Schema and Metadata Models for Clinical GraphRAG.
Handles unstructured clinical notes, embeddings, and patient-filtered chunk metadata.
"""

from typing import List, Optional, Literal, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field


ClinicalDocumentType = Literal[
    "progress_note",
    "lab_report",
    "discharge_summary",
    "radiology_report",
    "consultation_note",
    "history_and_physical"
]


class VectorMetadata(BaseModel):
    """
    Metadata attached to each chunk in the vector store.
    Strictly enforces patient_id isolation, document classification, and timestamp.
    """
    patient_id: str = Field(..., description="Target patient ID for scoped vector search")
    document_type: ClinicalDocumentType = Field(..., description="Clinical document category")
    timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat(),
        description="Clinical event timestamp (ISO 8601) to prioritize recent clinical history"
    )
    source_document_id: Optional[str] = Field(None, description="Original raw document ID")
    chunk_index: int = Field(0, description="Sequential position of chunk within the document")


class ClinicalChunk(BaseModel):
    """
    Represents an ingested text chunk ready for vector indexing.
    """
    chunk_id: str = Field(..., description="Unique chunk identifier")
    text: str = Field(..., description="Unstructured clinical text content")
    metadata: VectorMetadata = Field(..., description="Patient ID and clinical metadata")
    embedding: Optional[List[float]] = Field(None, description="Dense embedding vector")
    token_count: Optional[int] = Field(None, description="Token length of this chunk")


class VectorSearchResult(BaseModel):
    """
    Result returned from scoped patient vector search.
    """
    chunk_id: str
    text: str
    metadata: VectorMetadata
    score: float = Field(..., description="Similarity score (cosine/inner product)")
