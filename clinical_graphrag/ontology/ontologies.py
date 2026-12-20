"""
Medical Ontology Metadata and Baseline Clinical Dictionaries.
Covers SNOMED CT, ICD-10, RxNorm, FDA NDC, and LOINC.
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel


class ConditionOntologyEntry(BaseModel):
    name: str
    icd10_code: str
    snomed_cid: str
    synonyms: List[str] = []
    category: str


class MedicationOntologyEntry(BaseModel):
    name: str
    rxnorm_code: str
    ndc_code: str
    drug_class: str
    synonyms: List[str] = []


class SymptomOntologyEntry(BaseModel):
    name: str
    snomed_cid: str
    synonyms: List[str] = []
    default_severity_scale: str = "1-10"


class ObservationOntologyEntry(BaseModel):
    test_name: str
    loinc_code: str
    unit: str
    normal_low: Optional[float] = None
    normal_high: Optional[float] = None
    synonyms: List[str] = []


# =====================================================================
# 1. CONDITIONS & DISEASES (ICD-10 + SNOMED CT)
# =====================================================================
CONDITIONS_ONTOLOGY: Dict[str, ConditionOntologyEntry] = {
    "Atrial Fibrillation": ConditionOntologyEntry(
        name="Atrial Fibrillation",
        icd10_code="I48.91",
        snomed_cid="49436004",
        synonyms=["afib", "a-fib", "auricular fibrillation", "atrial fib"],
        category="Cardiology"
    ),
    "Essential Hypertension": ConditionOntologyEntry(
        name="Essential Hypertension",
        icd10_code="I10",
        snomed_cid="38341003",
        synonyms=["hypertension", "high blood pressure", "htn"],
        category="Cardiology"
    ),
    "Type 2 Diabetes Mellitus": ConditionOntologyEntry(
        name="Type 2 Diabetes Mellitus",
        icd10_code="E11.9",
        snomed_cid="44054006",
        synonyms=["t2dm", "type 2 diabetes", "adult-onset diabetes", "diabetes mellitus type 2"],
        category="Endocrinology"
    ),
    "Chronic Kidney Disease": ConditionOntologyEntry(
        name="Chronic Kidney Disease",
        icd10_code="N18.9",
        snomed_cid="709044004",
        synonyms=["ckd", "chronic renal disease", "chronic renal failure", "renal insufficiency"],
        category="Nephrology"
    ),
    "Peptic Ulcer Disease": ConditionOntologyEntry(
        name="Peptic Ulcer Disease",
        icd10_code="K27.9",
        snomed_cid="13200003",
        synonyms=["pud", "peptic ulcer", "gastric ulcer", "stomach ulcer"],
        category="Gastroenterology"
    ),
    "Heart Failure": ConditionOntologyEntry(
        name="Heart Failure",
        icd10_code="I50.9",
        snomed_cid="84114007",
        synonyms=["chf", "congestive heart failure", "cardiac failure"],
        category="Cardiology"
    ),
    "Acute Myocardial Infarction": ConditionOntologyEntry(
        name="Acute Myocardial Infarction",
        icd10_code="I21.9",
        snomed_cid="22298006",
        synonyms=["ami", "heart attack", "myocardial infarction", "coronary occlusion"],
        category="Cardiology"
    ),
    "Asthma": ConditionOntologyEntry(
        name="Asthma",
        icd10_code="J45.909",
        snomed_cid="195967001",
        synonyms=["bronchial asthma", "reactive airway disease"],
        category="Pulmonology"
    ),
    "Deep Vein Thrombosis": ConditionOntologyEntry(
        name="Deep Vein Thrombosis",
        icd10_code="I82.40",
        snomed_cid="128053003",
        synonyms=["dvt", "deep venous thrombosis", "venous thromboembolism"],
        category="Hematology"
    ),
    "Severe Hypotension": ConditionOntologyEntry(
        name="Severe Hypotension",
        icd10_code="I95.9",
        snomed_cid="45007003",
        synonyms=["hypotension", "low blood pressure", "vascular collapse"],
        category="Cardiology"
    ),
}

# =====================================================================
# 2. SYMPTOMS (SNOMED CT)
# =====================================================================
SYMPTOMS_ONTOLOGY: Dict[str, SymptomOntologyEntry] = {
    "Migraine": SymptomOntologyEntry(
        name="Migraine",
        snomed_cid="37796009",
        synonyms=["migraine headache", "hemicrania", "migrainous episode"]
    ),
    "Chest Pain": SymptomOntologyEntry(
        name="Chest Pain",
        snomed_cid="29857009",
        synonyms=["angina", "thoracic pain", "precordial pain", "chest tightness"]
    ),
    "Dyspnea": SymptomOntologyEntry(
        name="Dyspnea",
        snomed_cid="267036007",
        synonyms=["shortness of breath", "sob", "breathlessness", "difficulty breathing"]
    ),
    "Palpitations": SymptomOntologyEntry(
        name="Palpitations",
        snomed_cid="80313002",
        synonyms=["irregular heartbeat", "racing heart", "fluttering heart"]
    ),
    "Fatigue": SymptomOntologyEntry(
        name="Fatigue",
        snomed_cid="84229001",
        synonyms=["tiredness", "exhaustion", "lethargy", "malaise"]
    ),
    "Dizziness": SymptomOntologyEntry(
        name="Dizziness",
        snomed_cid="404640003",
        synonyms=["lightheadedness", "vertigo", "giddiness"]
    ),
    "Peripheral Edema": SymptomOntologyEntry(
        name="Peripheral Edema",
        snomed_cid="267038008",
        synonyms=["leg swelling", "ankle swelling", "fluid retention"]
    ),
}

# =====================================================================
# 3. DRUGS & MEDICATIONS (RxNorm + FDA NDC)
# =====================================================================
MEDICATIONS_ONTOLOGY: Dict[str, MedicationOntologyEntry] = {
    "Lisinopril": MedicationOntologyEntry(
        name="Lisinopril",
        rxnorm_code="29046",
        ndc_code="68180-514-01",
        drug_class="ACE Inhibitor",
        synonyms=["prinivil", "zestril"]
    ),
    "Warfarin": MedicationOntologyEntry(
        name="Warfarin",
        rxnorm_code="11289",
        ndc_code="00056-0170-70",
        drug_class="Anticoagulant",
        synonyms=["coumadin", "jantoven"]
    ),
    "Metoprolol": MedicationOntologyEntry(
        name="Metoprolol",
        rxnorm_code="6918",
        ndc_code="00781-5178-01",
        drug_class="Beta Blocker",
        synonyms=["lopressor", "toprol-xl", "metoprolol succinate", "metoprolol tartrate"]
    ),
    "Sildenafil": MedicationOntologyEntry(
        name="Sildenafil",
        rxnorm_code="36141",
        ndc_code="00069-4210-66",
        drug_class="PDE5 Inhibitor",
        synonyms=["viagra", "revatio"]
    ),
    "Nitroglycerin": MedicationOntologyEntry(
        name="Nitroglycerin",
        rxnorm_code="7052",
        ndc_code="00071-0418-24",
        drug_class="Nitrate Vasodilator",
        synonyms=["nitrostat", "nitrolingual", "glyceryl trinitrate"]
    ),
    "Apixaban": MedicationOntologyEntry(
        name="Apixaban",
        rxnorm_code="1364430",
        ndc_code="00003-0894-21",
        drug_class="Direct Factor Xa Inhibitor",
        synonyms=["eliquis"]
    ),
    "Aspirin": MedicationOntologyEntry(
        name="Aspirin",
        rxnorm_code="1191",
        ndc_code="00904-7915-60",
        drug_class="Antiplatelet / NSAID",
        synonyms=["acetylsalicylic acid", "asa", "ecotrin", "bayer"]
    ),
    "Ibuprofen": MedicationOntologyEntry(
        name="Ibuprofen",
        rxnorm_code="5640",
        ndc_code="00536-1033-01",
        drug_class="NSAID",
        synonyms=["advil", "motrin"]
    ),
    "Metformin": MedicationOntologyEntry(
        name="Metformin",
        rxnorm_code="6809",
        ndc_code="50090-0197-00",
        drug_class="Biguanide",
        synonyms=["glucophage", "fortamet"]
    ),
    "Amlodipine": MedicationOntologyEntry(
        name="Amlodipine",
        rxnorm_code="17767",
        ndc_code="00093-3174-05",
        drug_class="Calcium Channel Blocker",
        synonyms=["norvasc"]
    ),
}

# =====================================================================
# 4. LAB RESULTS & OBSERVATIONS (LOINC)
# =====================================================================
OBSERVATIONS_ONTOLOGY: Dict[str, ObservationOntologyEntry] = {
    "Creatinine": ObservationOntologyEntry(
        test_name="Creatinine",
        loinc_code="2160-0",
        unit="mg/dL",
        normal_low=0.6,
        normal_high=1.2,
        synonyms=["serum creatinine", "creat", "serum creat"]
    ),
    "Troponin I": ObservationOntologyEntry(
        test_name="Troponin I",
        loinc_code="10839-9",
        unit="ng/mL",
        normal_low=0.0,
        normal_high=0.04,
        synonyms=["cardiac troponin i", "ctni", "trop i"]
    ),
    "Hemoglobin A1c": ObservationOntologyEntry(
        test_name="Hemoglobin A1c",
        loinc_code="4548-4",
        unit="%",
        normal_low=4.0,
        normal_high=5.6,
        synonyms=["hba1c", "a1c", "glycated hemoglobin"]
    ),
    "Potassium": ObservationOntologyEntry(
        test_name="Potassium",
        loinc_code="2823-3",
        unit="mEq/L",
        normal_low=3.5,
        normal_high=5.0,
        synonyms=["serum potassium", "k+", "potassium level"]
    ),
    "INR": ObservationOntologyEntry(
        test_name="INR",
        loinc_code="6301-6",
        unit="ratio",
        normal_low=0.8,
        normal_high=1.1,
        synonyms=["prothrombin time inr", "pt-inr", "international normalized ratio"]
    ),
    "eGFR": ObservationOntologyEntry(
        test_name="eGFR",
        loinc_code="33914-3",
        unit="mL/min/1.73m2",
        normal_low=60.0,
        normal_high=120.0,
        synonyms=["estimated gfr", "glomerular filtration rate"]
    ),
}

# =====================================================================
# 5. BASELINE KNOWLEDGE GRAPH CONTRAINDICATIONS & DRUG INTERACTIONS
# =====================================================================

BASELINE_CONTRAINDICATIONS = [
    {
        "medication": "Sildenafil",
        "condition": "Severe Hypotension",
        "severity": "absolute",
        "mechanism": "Concomitant use or presence of severe vascular instability causes fatal refractory hypotension via cGMP cascade."
    },
    {
        "medication": "Warfarin",
        "condition": "Peptic Ulcer Disease",
        "severity": "absolute",
        "mechanism": "Anticoagulation in presence of active mucosal erosion causes severe, potentially fatal gastrointestinal hemorrhage."
    },
    {
        "medication": "Ibuprofen",
        "condition": "Chronic Kidney Disease",
        "severity": "relative",
        "mechanism": "Inhibition of renal vasodilatory prostaglandins decreases renal perfusion and precipitously accelerates nephrotoxicity."
    },
    {
        "medication": "Ibuprofen",
        "condition": "Peptic Ulcer Disease",
        "severity": "absolute",
        "mechanism": "Non-selective COX inhibition strips gastric mucosal barrier and exacerbates active gastric ulceration and perforation."
    },
    {
        "medication": "Lisinopril",
        "condition": "Chronic Kidney Disease",
        "severity": "relative",
        "mechanism": "Efferent arteriolar vasodilation can precipitate sharp reduction in glomerular filtration in advanced renal insufficiency."
    }
]

BASELINE_INTERACTIONS = [
    {
        "medication_1": "Sildenafil",
        "medication_2": "Nitroglycerin",
        "risk_level": "high",
        "description": "Absolute contraindication: Nitrates and PDE5 inhibitors both amplify cGMP, provoking precipitous, lethal cardiovascular collapse."
    },
    {
        "medication_1": "Warfarin",
        "medication_2": "Aspirin",
        "risk_level": "high",
        "description": "High risk of life-threatening major bleeding due to simultaneous antiplatelet and anticoagulant effects."
    },
    {
        "medication_1": "Warfarin",
        "medication_2": "Ibuprofen",
        "risk_level": "high",
        "description": "Increased risk of severe GI hemorrhage and displacement of warfarin protein binding."
    },
    {
        "medication_1": "Lisinopril",
        "medication_2": "Potassium",
        "risk_level": "mod",
        "description": "ACE inhibitors reduce aldosterone secretion, risking severe symptomatic hyperkalemia when combined with potassium agents."
    }
]

BASELINE_TREATMENTS = [
    {
        "medication": "Metoprolol",
        "condition": "Atrial Fibrillation",
        "efficacy_rating": "high",
        "evidence_level": "Class I Level A"
    },
    {
        "medication": "Apixaban",
        "condition": "Atrial Fibrillation",
        "efficacy_rating": "very high",
        "evidence_level": "Class I Level A"
    },
    {
        "medication": "Warfarin",
        "condition": "Atrial Fibrillation",
        "efficacy_rating": "high",
        "evidence_level": "Class I Level A"
    },
    {
        "medication": "Lisinopril",
        "condition": "Essential Hypertension",
        "efficacy_rating": "high",
        "evidence_level": "Class I Level A"
    },
    {
        "medication": "Amlodipine",
        "condition": "Essential Hypertension",
        "efficacy_rating": "high",
        "evidence_level": "Class I Level A"
    },
    {
        "medication": "Metformin",
        "condition": "Type 2 Diabetes Mellitus",
        "efficacy_rating": "very high",
        "evidence_level": "Class I Level A"
    }
]
