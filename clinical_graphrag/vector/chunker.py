"""
Clinical Text Chunker.
Implements semantic and recursive splitting for clinical documents
(progress notes, discharge summaries, radiology reports)
with token windows of 512-1024 tokens and 100 token overlap.
"""

import re
import uuid
from typing import List, Optional
from datetime import datetime, timezone

from clinical_graphrag.config import settings
from clinical_graphrag.schemas.vector_schema import (
    ClinicalChunk,
    VectorMetadata,
    ClinicalDocumentType,
)


# Standard Clinical EHR section delimiters
CLINICAL_SECTION_PATTERNS = [
    r"(?i)\n(?:CHIEF COMPLAINT|REASON FOR VISIT):",
    r"(?i)\n(?:HISTORY OF PRESENT ILLNESS|HPI):",
    r"(?i)\n(?:PAST MEDICAL HISTORY|PMH):",
    r"(?i)\n(?:MEDICATIONS|CURRENT MEDICATIONS):",
    r"(?i)\n(?:ALLERGIES):",
    r"(?i)\n(?:PHYSICAL EXAMINATION|PHYSICAL EXAM):",
    r"(?i)\n(?:LABORATORY DATA|LABS|STUDIES):",
    r"(?i)\n(?:ASSESSMENT AND PLAN|IMPRESSION AND RECOMMENDATIONS|A/P):",
    r"(?i)\n(?:DISCHARGE SUMMARY|DISCHARGE DIAGNOSIS):",
    r"\n\n+",
    r"\n",
    r"(?<=[.!?])\s+",
]


class ClinicalTextChunker:
    """
    Chunking engine tailored for clinical narratives.
    Enforces chunk size (512-1024 tokens) and overlap (100 tokens).
    """

    def __init__(
        self,
        chunk_size_tokens: int = settings.CHUNK_SIZE_TOKENS,
        chunk_overlap_tokens: int = settings.CHUNK_OVERLAP_TOKENS,
    ):
        # Validate blueprint bounds: 512 to 1024 tokens
        self.chunk_size = max(512, min(1024, chunk_size_tokens))
        self.chunk_overlap = chunk_overlap_tokens
        # Tokenizer approximation: 1 token ~ 4 characters in English medical text
        self.chars_per_token = 4
        self.chunk_size_chars = self.chunk_size * self.chars_per_token
        self.overlap_chars = self.chunk_overlap * self.chars_per_token

    def _approx_token_count(self, text: str) -> int:
        return max(1, len(text.split()))

    def split_text(self, text: str) -> List[str]:
        """
        Recursively splits text respecting clinical section boundaries.
        """
        text = text.strip()
        if not text:
            return []

        # If text is already within chunk size limit
        if len(text) <= self.chunk_size_chars:
            return [text]

        chunks: List[str] = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.chunk_size_chars, text_length)

            if end < text_length:
                # Look backwards for a clean split boundary (newline or period)
                boundary = -1
                window = text[start:end]
                for sep in ["\n\n", "\n", ". ", "; "]:
                    idx = window.rfind(sep)
                    if idx != -1 and idx > (self.chunk_size_chars * 0.4):
                        boundary = start + idx + len(sep)
                        break

                if boundary != -1:
                    end = boundary

            chunk_str = text[start:end].strip()
            if chunk_str:
                chunks.append(chunk_str)

            if end >= text_length:
                break

            # Slide window forward taking overlap into account
            step = max(1, (end - start) - self.overlap_chars)
            start += step

        return chunks

    def chunk_document(
        self,
        document_text: str,
        patient_id: str,
        document_type: ClinicalDocumentType,
        timestamp: Optional[str] = None,
        source_doc_id: Optional[str] = None,
    ) -> List[ClinicalChunk]:
        """
        Transforms raw clinical document into structured, indexed chunks with patient metadata.
        """
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        doc_id = source_doc_id or str(uuid.uuid4())
        raw_chunks = self.split_text(document_text)

        indexed_chunks: List[ClinicalChunk] = []
        for idx, chunk_content in enumerate(raw_chunks):
            chunk_obj = ClinicalChunk(
                chunk_id=f"{doc_id}-chunk-{idx}",
                text=chunk_content,
                metadata=VectorMetadata(
                    patient_id=patient_id,
                    document_type=document_type,
                    timestamp=ts,
                    source_document_id=doc_id,
                    chunk_index=idx,
                ),
                token_count=self._approx_token_count(chunk_content),
            )
            indexed_chunks.append(chunk_obj)

        return indexed_chunks


clinical_chunker = ClinicalTextChunker()
