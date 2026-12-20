"""
Knowledge Graph Seeding Script for Clinical GraphRAG.
Ingests standard medical ontologies (SNOMED CT, ICD-10, RxNorm, LOINC),
baseline contraindications, drug interactions, and sample patient cohorts (including P-98765).
"""

import logging
from typing import Any
from clinical_graphrag.ontology.ontologies import (
    CONDITIONS_ONTOLOGY,
    SYMPTOMS_ONTOLOGY,
    MEDICATIONS_ONTOLOGY,
    OBSERVATIONS_ONTOLOGY,
    BASELINE_CONTRAINDICATIONS,
    BASELINE_INTERACTIONS,
    BASELINE_TREATMENTS,
)
from clinical_graphrag.schemas.graph_schema import (
    PatientNode,
    ConditionNode,
    MedicationNode,
    SymptomNode,
    ObservationNode,
)

logger = logging.getLogger(__name__)


def seed_knowledge_graph(engine: Any) -> None:
    """
    Populates the static knowledge graph before patient data arrives,
    then ingests reference patient records. Works with either Neo4j or MemoryGraphEngine.
    """
    logger.info("Starting knowledge graph seeding...")

    # 1. Seed Conditions
    for i, (name, entry) in enumerate(CONDITIONS_ONTOLOGY.items(), start=101):
        cond_id = f"C-{i}"
        cond = ConditionNode(
            condition_id=cond_id,
            name=entry.name,
            icd10_code=entry.icd10_code,
            snomed_cid=entry.snomed_cid
        )
        engine.add_condition(cond)

    # 2. Seed Medications
    for i, (name, entry) in enumerate(MEDICATIONS_ONTOLOGY.items(), start=401):
        drug_id = f"D-{i}"
        med = MedicationNode(
            drug_id=drug_id,
            name=entry.name,
            rxnorm_code=entry.rxnorm_code,
            drug_class=entry.drug_class
        )
        engine.add_medication(med)

    # 3. Seed Symptoms
    for i, (name, entry) in enumerate(SYMPTOMS_ONTOLOGY.items(), start=1):
        symp_id = f"S-{i:03d}"
        symp = SymptomNode(
            symptom_id=symp_id,
            name=entry.name,
            severity_scale=entry.default_severity_scale
        )
        engine.add_symptom(symp)

    # 4. Seed Observations
    for i, (name, entry) in enumerate(OBSERVATIONS_ONTOLOGY.items(), start=80):
        lab_id = "L-88" if entry.test_name == "Creatinine" else f"L-{i}"
        val = f"{entry.normal_high or 1.0} {entry.unit}"
        obs = ObservationNode(
            lab_id=lab_id,
            test_name=entry.test_name,
            loinc_code=entry.loinc_code,
            value=val
        )
        engine.add_observation(obs)

    # 5. Seed Medication TREATS Condition
    for treat in BASELINE_TREATMENTS:
        med_node = f"Medication:{treat['medication']}"
        cond_node = f"Condition:{treat['condition']}"
        engine.add_relationship(
            source_id=med_node,
            target_id=cond_node,
            rel_type="TREATS",
            properties={
                "efficacy_rating": treat["efficacy_rating"],
                "evidence_level": treat["evidence_level"]
            }
        )

    # 6. Seed Medication CONTRAINDICATES Condition
    for contra in BASELINE_CONTRAINDICATIONS:
        med_node = f"Medication:{contra['medication']}"
        cond_node = f"Condition:{contra['condition']}"
        engine.add_relationship(
            source_id=med_node,
            target_id=cond_node,
            rel_type="CONTRAINDICATES",
            properties={
                "severity": contra["severity"],
                "mechanism": contra["mechanism"]
            }
        )

    # 7. Seed Medication INTERACTS_WITH Medication
    for inter in BASELINE_INTERACTIONS:
        m1_node = f"Medication:{inter['medication_1']}"
        m2_node = f"Medication:{inter['medication_2']}"
        engine.add_relationship(
            source_id=m1_node,
            target_id=m2_node,
            rel_type="INTERACTS_WITH",
            properties={
                "risk_level": inter["risk_level"],
                "description": inter["description"]
            }
        )

    # 8. Seed Reference Patient: P-98765 (from Blueprint)
    p1 = PatientNode(patient_id="P-98765", age=45, gender="M", blood_type="O+")
    p1_node = engine.add_patient(p1)

    # P-98765 HAS_CONDITION Condition C-102 (Atrial Fibrillation)
    engine.add_relationship(
        source_id=p1_node,
        target_id="Condition:Atrial Fibrillation",
        rel_type="HAS_CONDITION",
        properties={"diagnosis_date": "2024-01-15", "status": "active"}
    )
    # P-98765 also has active Peptic Ulcer Disease (critical for contraindication testing)
    engine.add_relationship(
        source_id=p1_node,
        target_id="Condition:Peptic Ulcer Disease",
        rel_type="HAS_CONDITION",
        properties={"diagnosis_date": "2024-01-20", "status": "active"}
    )

    # P-98765 TAKES Medication D-404 (Lisinopril)
    engine.add_relationship(
        source_id=p1_node,
        target_id="Medication:Lisinopril",
        rel_type="TAKES",
        properties={"dosage": "10mg", "frequency": "once daily", "start_date": "2023-11-01"}
    )

    # P-98765 PRESENTS_WITH Symptom S-005 (Migraine)
    engine.add_relationship(
        source_id=p1_node,
        target_id="Symptom:Migraine",
        rel_type="PRESENTS_WITH",
        properties={"onset_date": "2024-02-10", "severity": "7/10"}
    )

    # P-98765 HAS_OBSERVATION Observation L-88 (Creatinine)
    engine.add_relationship(
        source_id=p1_node,
        target_id="Observation:L-88",
        rel_type="HAS_OBSERVATION",
        properties={"test_date": "2024-02-01", "flag": "normal"}
    )

    # 9. Seed Secondary Patient: P-45101 (CKD & Hypertension profile)
    p2 = PatientNode(patient_id="P-45101", age=68, gender="F", blood_type="A+")
    p2_node = engine.add_patient(p2)
    engine.add_relationship(
        source_id=p2_node,
        target_id="Condition:Essential Hypertension",
        rel_type="HAS_CONDITION",
        properties={"diagnosis_date": "2022-05-10", "status": "active"}
    )
    engine.add_relationship(
        source_id=p2_node,
        target_id="Condition:Chronic Kidney Disease",
        rel_type="HAS_CONDITION",
        properties={"diagnosis_date": "2023-08-14", "status": "active"}
    )
    engine.add_relationship(
        source_id=p2_node,
        target_id="Medication:Amlodipine",
        rel_type="TAKES",
        properties={"dosage": "5mg", "frequency": "once daily", "start_date": "2022-06-01"}
    )
    engine.add_relationship(
        source_id=p2_node,
        target_id="Symptom:Fatigue",
        rel_type="PRESENTS_WITH",
        properties={"onset_date": "2024-01-05", "severity": "moderate"}
    )

    logger.info("Knowledge graph seeding completed successfully.")
