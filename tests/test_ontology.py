"""
Test Medical Ontology Metadata & Entity Linking Gate.
Verifies SNOMED CT, ICD-10, RxNorm, LOINC resolution and confidence threshold > 0.85.
"""

import pytest
from clinical_graphrag.ontology.entity_linker import entity_linker


def test_condition_linking_snomed_icd10():
    # Canonical name
    res1 = entity_linker.link_condition("Atrial Fibrillation")
    assert res1.is_linked is True
    assert res1.confidence_score > 0.85
    assert res1.ontology_codes["icd10_code"] == "I48.91"
    assert res1.ontology_codes["snomed_cid"] == "49436004"

    # Common clinical acronym
    res2 = entity_linker.link_condition("AFib")
    assert res2.is_linked is True
    assert res2.confidence_score > 0.85
    assert res2.standard_name == "Atrial Fibrillation"
    assert res2.ontology_codes["icd10_code"] == "I48.91"


def test_medication_linking_rxnorm_ndc():
    # Brand name linking to generic
    res = entity_linker.link_medication("Viagra")
    assert res.is_linked is True
    assert res.confidence_score > 0.85
    assert res.standard_name == "Sildenafil"
    assert res.ontology_codes["rxnorm_code"] == "36141"
    assert res.metadata["class"] == "PDE5 Inhibitor"

    # Generic name
    res2 = entity_linker.link_medication("Lisinopril")
    assert res2.is_linked is True
    assert res2.ontology_codes["rxnorm_code"] == "29046"
    assert res2.metadata["class"] == "ACE Inhibitor"


def test_observation_linking_loinc():
    res = entity_linker.link_observation("Serum Creatinine")
    assert res.is_linked is True
    assert res.confidence_score > 0.85
    assert res.ontology_codes["loinc_code"] == "2160-0"


def test_threshold_rejection():
    # Non-medical or low confidence string must be rejected (is_linked=False)
    res = entity_linker.link_entity("Completely Unrelated Garbage Word 12345")
    assert res.is_linked is False
    assert res.confidence_score <= 0.85
