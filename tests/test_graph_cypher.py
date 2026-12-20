"""
Test Graph Service & Cypher Safety Constraints.
Validates NOT EXISTS { (m)-[:CONTRAINDICATES]->(c) } rule for treatments.
"""

import pytest
from clinical_graphrag.graph.graph_service import graph_service


def test_patient_profile_retrieval():
    prof = graph_service.get_patient_profile("P-98765")
    assert prof is not None
    assert prof["patient"]["patient_id"] == "P-98765"
    assert prof["patient"]["age"] == 45
    assert prof["patient"]["gender"] == "M"

    cond_names = [c["condition"]["name"] for c in prof["conditions"]]
    assert "Atrial Fibrillation" in cond_names
    assert "Peptic Ulcer Disease" in cond_names


def test_safe_treatment_excludes_contraindicated_drugs():
    # P-98765 has active Peptic Ulcer Disease.
    # Warfarin TREATS Atrial Fibrillation, but CONTRAINDICATES Peptic Ulcer Disease.
    # Therefore, Warfarin must be excluded from safe treatments.
    safe_treatments = graph_service.find_safe_treatments("P-98765", "Atrial Fibrillation")
    safe_med_names = [s["medication"] for s in safe_treatments]

    assert "Warfarin" not in safe_med_names
    assert "Metoprolol" in safe_med_names
    assert "Apixaban" in safe_med_names


def test_contraindication_path_detection():
    # Check that Warfarin contraindication is detected with full graph path
    contras = graph_service.find_contraindications("P-98765", "Warfarin")
    assert len(contras) >= 1
    c = contras[0]
    assert c["medication"] == "Warfarin"
    assert c["condition"] == "Peptic Ulcer Disease"
    assert c["severity"] == "absolute"
    assert "[:CONTRAINDICATES" in c["path"]
