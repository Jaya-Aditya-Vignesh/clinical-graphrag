"""
Graph Schema Definitions for Clinical GraphRAG.
Constrained strictly to the node labels, properties, and relationship types defined in the specification.
"""

from typing import Optional, Literal, Dict, Any, List
from pydantic import BaseModel, Field, ConfigDict


# =====================================================================
# 1. NODE SCHEMAS
# =====================================================================

class PatientNode(BaseModel):
    """
    Patient node representing a clinical subject.
    Example: patient_id='P-98765', age=45, gender='M', blood_type='O+'
    """
    patient_id: str = Field(..., description="Unique Patient Identifier (e.g. P-98765)")
    age: int = Field(..., description="Age in years")
    gender: str = Field(..., description="Biological sex / gender (e.g. M, F)")
    blood_type: str = Field(..., description="Blood type (e.g. O+, A-, B+)")


class ConditionNode(BaseModel):
    """
    Condition node representing a clinical diagnosis or medical condition.
    Example: condition_id='C-102', name='Atrial Fibrillation', icd10_code='I48.91', snomed_cid='49436004'
    """
    condition_id: str = Field(..., description="Unique Condition ID (e.g. C-102)")
    name: str = Field(..., description="Standardized clinical condition name")
    icd10_code: str = Field(..., description="ICD-10 classification code (e.g. I48.91)")
    snomed_cid: str = Field(..., description="SNOMED CT Concept Identifier")


class MedicationNode(BaseModel):
    """
    Medication node representing a pharmaceutical substance or drug.
    Example: drug_id='D-404', name='Lisinopril', rxnorm_code='29046', drug_class='ACE Inhibitor'
    """
    drug_id: str = Field(..., description="Unique Drug Identifier (e.g. D-404)")
    name: str = Field(..., description="Drug brand or generic name")
    rxnorm_code: str = Field(..., description="RxNorm standardized code")
    drug_class: str = Field(..., alias="class", description="Therapeutic drug class (e.g. ACE Inhibitor)")

    model_config = ConfigDict(populate_by_name=True)


class SymptomNode(BaseModel):
    """
    Symptom node representing clinical symptoms experienced by the patient.
    Example: symptom_id='S-005', name='Migraine', severity_scale='1-10'
    """
    symptom_id: str = Field(..., description="Unique Symptom Identifier (e.g. S-005)")
    name: str = Field(..., description="Standardized symptom name")
    severity_scale: str = Field(default="1-10", description="Severity measurement scale (e.g. 1-10, mild/mod/severe)")


class ObservationNode(BaseModel):
    """
    Observation node representing laboratory results, vitals, or clinical tests.
    Example: lab_id='L-88', test_name='Creatinine', loinc_code='2160-0', value='1.2 mg/dL'
    """
    lab_id: str = Field(..., description="Unique Lab/Observation Identifier (e.g. L-88)")
    test_name: str = Field(..., description="Clinical test name (e.g. Creatinine, Troponin-I)")
    loinc_code: str = Field(..., description="LOINC code for the test")
    value: str = Field(..., description="Measured value with unit (e.g. 1.2 mg/dL)")


# =====================================================================
# 2. DIRECTED RELATIONSHIPS (EDGES)
# =====================================================================

class HasConditionEdge(BaseModel):
    """
    (Patient)-[:HAS_CONDITION]->(Condition)
    Properties: diagnosis_date, status (active/resolved)
    """
    diagnosis_date: str = Field(..., description="Date of diagnosis (YYYY-MM-DD)")
    status: Literal["active", "resolved"] = Field(..., description="Clinical status: active or resolved")


class TakesMedicationEdge(BaseModel):
    """
    (Patient)-[:TAKES]->(Medication)
    Properties: dosage, frequency, start_date
    """
    dosage: str = Field(..., description="Medication dose (e.g. 10mg, 500mg)")
    frequency: str = Field(..., description="Dosing schedule (e.g. once daily, BID)")
    start_date: str = Field(..., description="Prescription start date (YYYY-MM-DD)")


class PresentsWithEdge(BaseModel):
    """
    (Patient)-[:PRESENTS_WITH]->(Symptom)
    Properties: onset_date, severity
    """
    onset_date: str = Field(..., description="Symptom onset date (YYYY-MM-DD)")
    severity: str = Field(..., description="Observed symptom severity rating")


class HasObservationEdge(BaseModel):
    """
    (Patient)-[:HAS_OBSERVATION]->(Observation)
    Properties: test_date, flag (normal/abnormal)
    """
    test_date: str = Field(..., description="Observation timestamp/date (YYYY-MM-DD)")
    flag: Literal["normal", "abnormal"] = Field(..., description="Clinical reference flag: normal or abnormal")


class TreatsEdge(BaseModel):
    """
    (Medication)-[:TREATS]->(Condition)
    Properties: efficacy_rating, evidence_level
    """
    efficacy_rating: str = Field(..., description="Efficacy rating (e.g. high, moderate, 85%)")
    evidence_level: str = Field(..., description="Clinical evidence grade (e.g. Class I Level A)")


class ContraindicatesEdge(BaseModel):
    """
    (Medication)-[:CONTRAINDICATES]->(Condition)
    Properties: severity (absolute/relative), mechanism
    """
    severity: Literal["absolute", "relative"] = Field(..., description="Contraindication severity: absolute or relative")
    mechanism: str = Field(..., description="Biological/pathophysiological mechanism")


class InteractsWithEdge(BaseModel):
    """
    (Medication)-[:INTERACTS_WITH]->(Medication)
    Properties: risk_level (high/mod/low), description
    """
    risk_level: Literal["high", "mod", "low"] = Field(..., description="Drug-Drug interaction risk tier")
    description: str = Field(..., description="Interaction mechanism and clinical consequence")


# =====================================================================
# 3. SCHEMA REGISTRY & NEO4J CONSTRAINTS DEFINITION
# =====================================================================

GRAPH_SCHEMA_METADATA = {
    "node_labels": {
        "Patient": ["patient_id", "age", "gender", "blood_type"],
        "Condition": ["condition_id", "name", "icd10_code", "snomed_cid"],
        "Medication": ["drug_id", "name", "rxnorm_code", "class"],
        "Symptom": ["symptom_id", "name", "severity_scale"],
        "Observation": ["lab_id", "test_name", "loinc_code", "value"],
    },
    "relationship_types": {
        "HAS_CONDITION": {"source": "Patient", "target": "Condition", "properties": ["diagnosis_date", "status"]},
        "TAKES": {"source": "Patient", "target": "Medication", "properties": ["dosage", "frequency", "start_date"]},
        "PRESENTS_WITH": {"source": "Patient", "target": "Symptom", "properties": ["onset_date", "severity"]},
        "HAS_OBSERVATION": {"source": "Patient", "target": "Observation", "properties": ["test_date", "flag"]},
        "TREATS": {"source": "Medication", "target": "Condition", "properties": ["efficacy_rating", "evidence_level"]},
        "CONTRAINDICATES": {"source": "Medication", "target": "Condition", "properties": ["severity", "mechanism"]},
        "INTERACTS_WITH": {"source": "Medication", "target": "Medication", "properties": ["risk_level", "description"]},
    }
}

# Strict Neo4j Cypher DDL for unique constraints and indices
NEO4J_DDL_CONSTRAINTS = [
    "CREATE CONSTRAINT patient_id_unique IF NOT EXISTS FOR (p:Patient) REQUIRE p.patient_id IS UNIQUE",
    "CREATE CONSTRAINT condition_id_unique IF NOT EXISTS FOR (c:Condition) REQUIRE c.condition_id IS UNIQUE",
    "CREATE CONSTRAINT drug_id_unique IF NOT EXISTS FOR (m:Medication) REQUIRE m.drug_id IS UNIQUE",
    "CREATE CONSTRAINT symptom_id_unique IF NOT EXISTS FOR (s:Symptom) REQUIRE s.symptom_id IS UNIQUE",
    "CREATE CONSTRAINT lab_id_unique IF NOT EXISTS FOR (o:Observation) REQUIRE o.lab_id IS UNIQUE",
    "CREATE INDEX condition_icd10 IF NOT EXISTS FOR (c:Condition) ON (c.icd10_code)",
    "CREATE INDEX condition_snomed IF NOT EXISTS FOR (c:Condition) ON (c.snomed_cid)",
    "CREATE INDEX medication_rxnorm IF NOT EXISTS FOR (m:Medication) ON (m.rxnorm_code)",
    "CREATE INDEX observation_loinc IF NOT EXISTS FOR (o:Observation) ON (o.loinc_code)",
]
