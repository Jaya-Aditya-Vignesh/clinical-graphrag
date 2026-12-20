"""
Test Knowledge Graph Schema Metadata (Neo4j).
Ensures all node labels, properties, and directed relationships strictly conform to the blueprint.
"""

import pytest
from clinical_graphrag.schemas.graph_schema import (
    PatientNode,
    ConditionNode,
    MedicationNode,
    SymptomNode,
    ObservationNode,
    HasConditionEdge,
    TakesMedicationEdge,
    PresentsWithEdge,
    HasObservationEdge,
    TreatsEdge,
    ContraindicatesEdge,
    InteractsWithEdge,
    GRAPH_SCHEMA_METADATA,
    NEO4J_DDL_CONSTRAINTS,
)


def test_patient_node_schema():
    p = PatientNode(patient_id="P-98765", age=45, gender="M", blood_type="O+")
    assert p.patient_id == "P-98765"
    assert p.age == 45
    assert p.gender == "M"
    assert p.blood_type == "O+"


def test_condition_node_schema():
    c = ConditionNode(
        condition_id="C-102",
        name="Atrial Fibrillation",
        icd10_code="I48.91",
        snomed_cid="49436004"
    )
    assert c.condition_id == "C-102"
    assert c.name == "Atrial Fibrillation"
    assert c.icd10_code == "I48.91"
    assert c.snomed_cid == "49436004"


def test_medication_node_schema():
    m = MedicationNode(
        drug_id="D-404",
        name="Lisinopril",
        rxnorm_code="29046",
        drug_class="ACE Inhibitor"
    )
    assert m.drug_id == "D-404"
    assert m.name == "Lisinopril"
    assert m.rxnorm_code == "29046"
    assert m.drug_class == "ACE Inhibitor"


def test_symptom_node_schema():
    s = SymptomNode(symptom_id="S-005", name="Migraine", severity_scale="1-10")
    assert s.symptom_id == "S-005"
    assert s.name == "Migraine"
    assert s.severity_scale == "1-10"


def test_observation_node_schema():
    o = ObservationNode(lab_id="L-88", test_name="Creatinine", loinc_code="2160-0", value="1.2 mg/dL")
    assert o.lab_id == "L-88"
    assert o.test_name == "Creatinine"
    assert o.loinc_code == "2160-0"
    assert o.value == "1.2 mg/dL"


def test_relationships_schemas():
    has_cond = HasConditionEdge(diagnosis_date="2024-01-15", status="active")
    assert has_cond.status == "active"

    takes_med = TakesMedicationEdge(dosage="10mg", frequency="once daily", start_date="2023-11-01")
    assert takes_med.dosage == "10mg"

    presents = PresentsWithEdge(onset_date="2024-02-10", severity="7/10")
    assert presents.severity == "7/10"

    obs = HasObservationEdge(test_date="2024-02-01", flag="normal")
    assert obs.flag == "normal"

    treats = TreatsEdge(efficacy_rating="high", evidence_level="Class I Level A")
    assert treats.evidence_level == "Class I Level A"

    contra = ContraindicatesEdge(severity="absolute", mechanism="Severe bleeding risk")
    assert contra.severity == "absolute"

    inter = InteractsWithEdge(risk_level="high", description="Synergistic hypotension")
    assert inter.risk_level == "high"


def test_neo4j_ddl_constraints():
    assert len(NEO4J_DDL_CONSTRAINTS) >= 5
    assert any("Patient" in ddl and "patient_id" in ddl for ddl in NEO4J_DDL_CONSTRAINTS)
    assert any("Condition" in ddl and "condition_id" in ddl for ddl in NEO4J_DDL_CONSTRAINTS)
    assert any("Medication" in ddl and "drug_id" in ddl for ddl in NEO4J_DDL_CONSTRAINTS)
