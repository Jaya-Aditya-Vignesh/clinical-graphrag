"""
Clinical Entity Linker.
Enforces the strict confidence score threshold (> 0.85) for linking extracted entities
to standard ontology codes (SNOMED CT, ICD-10, RxNorm, FDA NDC, LOINC) before committing to Neo4j.
"""

import re
from difflib import SequenceMatcher
from typing import Optional, Dict, Any, Tuple, List
from pydantic import BaseModel, Field

from clinical_graphrag.config import settings
from clinical_graphrag.ontology.ontologies import (
    CONDITIONS_ONTOLOGY,
    SYMPTOMS_ONTOLOGY,
    MEDICATIONS_ONTOLOGY,
    OBSERVATIONS_ONTOLOGY,
    ConditionOntologyEntry,
    MedicationOntologyEntry,
    SymptomOntologyEntry,
    ObservationOntologyEntry,
)


class EntityLinkingResult(BaseModel):
    raw_text: str
    entity_type: str  # "Condition", "Medication", "Symptom", "Observation"
    standard_name: str
    confidence_score: float
    is_linked: bool
    ontology_codes: Dict[str, str] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


def _normalize_text(text: str) -> str:
    """Normalizes string for clinical entity matching."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    return text


def _compute_similarity(a: str, b: str) -> float:
    """Computes string similarity metric combining token matching and sequence matching."""
    norm_a = _normalize_text(a)
    norm_b = _normalize_text(b)
    
    if norm_a == norm_b:
        return 1.0
        
    # Check if one is a direct substring of another with high coverage
    if norm_a in norm_b or norm_b in norm_a:
        len_ratio = min(len(norm_a), len(norm_b)) / max(len(norm_a), len(norm_b))
        if len_ratio > 0.6:
            return 0.90 + (0.09 * len_ratio)
            
    # Sequence matcher ratio
    seq_ratio = SequenceMatcher(None, norm_a, norm_b).ratio()
    
    # Token set ratio for multi-word clinical phrases
    tokens_a = set(norm_a.split())
    tokens_b = set(norm_b.split())
    if tokens_a and tokens_b:
        jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
        combined = max(seq_ratio, (seq_ratio * 0.5 + jaccard * 0.5))
        return round(combined, 4)
        
    return round(seq_ratio, 4)


class ClinicalEntityLinker:
    """
    Authoritative Entity Linker implementing the > 0.85 confidence gate.
    """

    def __init__(self, threshold: float = settings.CONFIDENCE_THRESHOLD):
        self.threshold = threshold

    def link_condition(self, text: str) -> EntityLinkingResult:
        """Links clinical condition text to ICD-10 and SNOMED CT."""
        best_match: Optional[ConditionOntologyEntry] = None
        best_score: float = 0.0
        norm_input = _normalize_text(text)

        for name, entry in CONDITIONS_ONTOLOGY.items():
            # Check canonical name
            score = _compute_similarity(norm_input, entry.name)
            if score > best_score:
                best_score = score
                best_match = entry

            # Check synonyms
            for syn in entry.synonyms:
                syn_score = _compute_similarity(norm_input, syn)
                if syn_score > best_score:
                    best_score = syn_score
                    best_match = entry

        is_linked = best_score > self.threshold and best_match is not None
        
        return EntityLinkingResult(
            raw_text=text,
            entity_type="Condition",
            standard_name=best_match.name if best_match else text,
            confidence_score=round(best_score, 4),
            is_linked=is_linked,
            ontology_codes={
                "icd10_code": best_match.icd10_code if best_match else "",
                "snomed_cid": best_match.snomed_cid if best_match else "",
            } if is_linked else {},
            metadata={"category": best_match.category if best_match else ""}
        )

    def link_medication(self, text: str) -> EntityLinkingResult:
        """Links medication text to RxNorm, FDA NDC, and therapeutic class."""
        best_match: Optional[MedicationOntologyEntry] = None
        best_score: float = 0.0
        norm_input = _normalize_text(text)

        for name, entry in MEDICATIONS_ONTOLOGY.items():
            score = _compute_similarity(norm_input, entry.name)
            if score > best_score:
                best_score = score
                best_match = entry

            for syn in entry.synonyms:
                syn_score = _compute_similarity(norm_input, syn)
                if syn_score > best_score:
                    best_score = syn_score
                    best_match = entry

        is_linked = best_score > self.threshold and best_match is not None

        return EntityLinkingResult(
            raw_text=text,
            entity_type="Medication",
            standard_name=best_match.name if best_match else text,
            confidence_score=round(best_score, 4),
            is_linked=is_linked,
            ontology_codes={
                "rxnorm_code": best_match.rxnorm_code if best_match else "",
                "ndc_code": best_match.ndc_code if best_match else "",
            } if is_linked else {},
            metadata={"class": best_match.drug_class if best_match else ""}
        )

    def link_symptom(self, text: str) -> EntityLinkingResult:
        """Links symptom text to SNOMED CT."""
        best_match: Optional[SymptomOntologyEntry] = None
        best_score: float = 0.0
        norm_input = _normalize_text(text)

        for name, entry in SYMPTOMS_ONTOLOGY.items():
            score = _compute_similarity(norm_input, entry.name)
            if score > best_score:
                best_score = score
                best_match = entry

            for syn in entry.synonyms:
                syn_score = _compute_similarity(norm_input, syn)
                if syn_score > best_score:
                    best_score = syn_score
                    best_match = entry

        is_linked = best_score > self.threshold and best_match is not None

        return EntityLinkingResult(
            raw_text=text,
            entity_type="Symptom",
            standard_name=best_match.name if best_match else text,
            confidence_score=round(best_score, 4),
            is_linked=is_linked,
            ontology_codes={
                "snomed_cid": best_match.snomed_cid if best_match else "",
            } if is_linked else {},
            metadata={"severity_scale": best_match.default_severity_scale if best_match else "1-10"}
        )

    def link_observation(self, text: str) -> EntityLinkingResult:
        """Links clinical observation/lab test to LOINC."""
        best_match: Optional[ObservationOntologyEntry] = None
        best_score: float = 0.0
        norm_input = _normalize_text(text)

        for name, entry in OBSERVATIONS_ONTOLOGY.items():
            score = _compute_similarity(norm_input, entry.test_name)
            if score > best_score:
                best_score = score
                best_match = entry

            for syn in entry.synonyms:
                syn_score = _compute_similarity(norm_input, syn)
                if syn_score > best_score:
                    best_score = syn_score
                    best_match = entry

        is_linked = best_score > self.threshold and best_match is not None

        return EntityLinkingResult(
            raw_text=text,
            entity_type="Observation",
            standard_name=best_match.test_name if best_match else text,
            confidence_score=round(best_score, 4),
            is_linked=is_linked,
            ontology_codes={
                "loinc_code": best_match.loinc_code if best_match else "",
            } if is_linked else {},
            metadata={"unit": best_match.unit if best_match else ""}
        )

    def link_entity(self, text: str, entity_type: Optional[str] = None) -> EntityLinkingResult:
        """
        Universal entity linker across all ontologies.
        If entity_type is omitted, searches across Condition, Medication, Symptom, and Observation,
        returning the highest-confidence link.
        """
        if entity_type == "Condition":
            return self.link_condition(text)
        elif entity_type in ("Medication", "DRUG"):
            return self.link_medication(text)
        elif entity_type in ("Symptom", "PROBLEM"):
            # Try condition first, then symptom
            cond_res = self.link_condition(text)
            symp_res = self.link_symptom(text)
            return cond_res if cond_res.confidence_score >= symp_res.confidence_score else symp_res
        elif entity_type in ("Observation", "TEST"):
            return self.link_observation(text)

        # Cross-ontology search
        candidates = [
            self.link_condition(text),
            self.link_medication(text),
            self.link_symptom(text),
            self.link_observation(text)
        ]
        best = max(candidates, key=lambda c: c.confidence_score)
        return best


entity_linker = ClinicalEntityLinker()
