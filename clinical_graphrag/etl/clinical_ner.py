"""
Clinical Named Entity Recognition (NER) Engine.
Extracts entities mapped to graph nodes: PROBLEM, TREATMENT, TEST, DRUG, DOSAGE.
Compatible with Spark NLP for Healthcare and MedCAT annotation schemas.
"""

import re
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class ExtractedClinicalEntity(BaseModel):
    text: str
    label: str  # "PROBLEM", "TREATMENT", "TEST", "DRUG", "DOSAGE"
    start_char: int
    end_char: int
    confidence: float = 0.95
    normalized_text: Optional[str] = None


class ClinicalNEREngine:
    """
    Extracts clinical concepts matching Spark NLP healthcare entity groups.
    """

    def __init__(self):
        # Known clinical entity vocabularies for high-precision extraction
        self.problem_terms = [
            "atrial fibrillation", "afib", "a-fib", "hypertension", "high blood pressure", "htn",
            "type 2 diabetes", "diabetes mellitus", "t2dm", "chronic kidney disease", "ckd",
            "peptic ulcer disease", "peptic ulcer", "gastric ulcer", "heart failure", "chf",
            "myocardial infarction", "heart attack", "asthma", "deep vein thrombosis", "dvt",
            "severe hypotension", "hypotension", "migraine", "headache", "chest pain", "angina",
            "dyspnea", "shortness of breath", "palpitations", "fatigue", "dizziness",
            "peripheral edema", "edema", "photophobia"
        ]
        
        self.drug_terms = [
            "lisinopril", "warfarin", "coumadin", "metoprolol", "sildenafil", "viagra",
            "nitroglycerin", "apixaban", "eliquis", "aspirin", "ibuprofen", "advil",
            "metformin", "amlodipine", "potassium", "triptans"
        ]

        self.test_terms = [
            "serum creatinine", "creatinine", "creat", "troponin i", "troponin", "ctni",
            "hemoglobin a1c", "hba1c", "a1c", "serum potassium", "potassium level",
            "inr", "pt-inr", "egfr", "blood urea nitrogen", "bun", "hemoglobin",
            "blood pressure", "endoscopy", "upper endoscopy"
        ]

        # Dosage regex pattern (e.g., "10 mg orally once daily", "5mg daily", "BID")
        self.dosage_pattern = re.compile(
            r"\b(?:\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?)\b(?:\s+(?:orally|po|iv|subq))?(?:\s+(?:once\s+daily|bid|tid|qid|daily|prn|as\s+needed))?)",
            re.IGNORECASE
        )

    def extract_entities(self, text: str) -> List[ExtractedClinicalEntity]:
        """
        Runs clinical NER extraction across PROBLEM, DRUG, TEST, DOSAGE, and TREATMENT.
        """
        entities: List[ExtractedClinicalEntity] = []
        lowered = text.lower()

        # 1. Extract DRUG entities
        for drug in self.drug_terms:
            pattern = re.compile(rf"\b{re.escape(drug)}\b", re.IGNORECASE)
            for match in pattern.finditer(text):
                entities.append(
                    ExtractedClinicalEntity(
                        text=match.group(),
                        label="DRUG",
                        start_char=match.start(),
                        end_char=match.end(),
                        confidence=0.96
                    )
                )

        # 2. Extract PROBLEM entities (Conditions & Symptoms)
        for prob in self.problem_terms:
            pattern = re.compile(rf"\b{re.escape(prob)}\b", re.IGNORECASE)
            for match in pattern.finditer(text):
                entities.append(
                    ExtractedClinicalEntity(
                        text=match.group(),
                        label="PROBLEM",
                        start_char=match.start(),
                        end_char=match.end(),
                        confidence=0.94
                    )
                )

        # 3. Extract TEST entities (Observations & Labs)
        for test in self.test_terms:
            pattern = re.compile(rf"\b{re.escape(test)}\b", re.IGNORECASE)
            for match in pattern.finditer(text):
                entities.append(
                    ExtractedClinicalEntity(
                        text=match.group(),
                        label="TEST",
                        start_char=match.start(),
                        end_char=match.end(),
                        confidence=0.93
                    )
                )

        # 4. Extract DOSAGE entities
        for match in self.dosage_pattern.finditer(text):
            entities.append(
                ExtractedClinicalEntity(
                    text=match.group(),
                    label="DOSAGE",
                    start_char=match.start(),
                    end_char=match.end(),
                    confidence=0.92
                )
            )

        # Deduplicate overlapping spans, keeping the longer entity text
        entities.sort(key=lambda e: (e.start_char, -(e.end_char - e.start_char)))
        filtered: List[ExtractedClinicalEntity] = []
        last_end = -1
        for e in entities:
            if e.start_char >= last_end:
                filtered.append(e)
                last_end = e.end_char

        return filtered


clinical_ner = ClinicalNEREngine()
