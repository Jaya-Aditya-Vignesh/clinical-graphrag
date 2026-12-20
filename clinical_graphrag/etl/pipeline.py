"""
Clinical ETL Pipeline.
Converts unstructured clinical notes into vector chunks and Neo4j graph nodes/edges,
enforcing the > 0.85 entity linking threshold.
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field

from clinical_graphrag.config import settings
from clinical_graphrag.schemas.vector_schema import ClinicalDocumentType
from clinical_graphrag.schemas.graph_schema import (
    ConditionNode,
    MedicationNode,
    SymptomNode,
    ObservationNode,
)
from clinical_graphrag.vector.chunker import clinical_chunker
from clinical_graphrag.vector.vector_store import vector_store
from clinical_graphrag.ontology.entity_linker import entity_linker, EntityLinkingResult
from clinical_graphrag.etl.clinical_ner import clinical_ner, ExtractedClinicalEntity
from clinical_graphrag.graph.graph_service import graph_service

logger = logging.getLogger(__name__)


class ETLIngestResult(BaseModel):
    patient_id: str
    document_type: str
    chunks_created: int
    extracted_entities_count: int
    committed_nodes: List[Dict[str, Any]] = Field(default_factory=list)
    committed_relationships: List[Dict[str, Any]] = Field(default_factory=list)
    rejected_entities: List[Dict[str, Any]] = Field(default_factory=list)


class ClinicalETLPipeline:
    """
    Orchestrates ingestion: Text -> Chunking & Vectors -> NER -> Entity Linking (>0.85) -> Graph Commit.
    """

    def __init__(self, threshold: float = settings.CONFIDENCE_THRESHOLD):
        self.threshold = threshold
        self.chunker = clinical_chunker
        self.vector_db = vector_store
        self.ner = clinical_ner
        self.linker = entity_linker
        self.graph = graph_service

    def process_document(
        self,
        text: str,
        patient_id: str,
        document_type: ClinicalDocumentType,
        timestamp: Optional[str] = None
    ) -> ETLIngestResult:
        """
        Executes end-to-end ingestion pipeline for a clinical note.
        """
        ts = timestamp or datetime.utcnow().strftime("%Y-%m-%d")
        
        # 1. Vector Database Chunking & Indexing
        chunks = self.chunker.chunk_document(
            document_text=text,
            patient_id=patient_id,
            document_type=document_type,
            timestamp=ts
        )
        self.vector_db.add_chunks(chunks)
        logger.info("Indexed %d chunks for patient %s in vector store", len(chunks), patient_id)

        # 2. Clinical NER Extraction
        entities = self.ner.extract_entities(text)
        logger.info("Extracted %d clinical entities from note", len(entities))

        committed_nodes: List[Dict[str, Any]] = []
        committed_rels: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        # Find any dosage extracted in document to associate with drugs
        extracted_dosages = [e.text for e in entities if e.label == "DOSAGE"]
        default_dosage = extracted_dosages[0] if extracted_dosages else "as directed"

        # 3. Entity Linking & Threshold Gate (> 0.85)
        for ent in entities:
            if ent.label == "DOSAGE":
                continue

            link_res: EntityLinkingResult = self.linker.link_entity(ent.text, ent.label)

            # Strict threshold check (> 0.85)
            if not link_res.is_linked or link_res.confidence_score <= self.threshold:
                rejected.append({
                    "raw_text": ent.text,
                    "label": ent.label,
                    "confidence_score": link_res.confidence_score,
                    "reason": f"Confidence {link_res.confidence_score} <= threshold {self.threshold} (Preventing graph hallucination)"
                })
                continue

            # 4. Commit Validated Nodes to Knowledge Graph
            p_node_id = f"Patient:{patient_id}"
            std_name = link_res.standard_name
            codes = link_res.ontology_codes

            if link_res.entity_type == "Condition":
                cond = ConditionNode(
                    condition_id=f"C-{abs(hash(std_name)) % 10000}",
                    name=std_name,
                    icd10_code=codes.get("icd10_code", "R69"),
                    snomed_cid=codes.get("snomed_cid", "000000")
                )
                self.graph.memory_engine.add_condition(cond)
                self.graph.memory_engine.add_relationship(
                    source_id=p_node_id,
                    target_id=f"Condition:{std_name}",
                    rel_type="HAS_CONDITION",
                    properties={"diagnosis_date": ts, "status": "active"}
                )
                committed_nodes.append({"type": "Condition", "name": std_name, "codes": codes})
                committed_rels.append({"type": "HAS_CONDITION", "target": std_name, "status": "active"})

            elif link_res.entity_type == "Medication":
                med = MedicationNode(
                    drug_id=f"D-{abs(hash(std_name)) % 10000}",
                    name=std_name,
                    rxnorm_code=codes.get("rxnorm_code", "0000"),
                    drug_class=link_res.metadata.get("class", "Therapeutic Agent")
                )
                self.graph.memory_engine.add_medication(med)
                self.graph.memory_engine.add_relationship(
                    source_id=p_node_id,
                    target_id=f"Medication:{std_name}",
                    rel_type="TAKES",
                    properties={"dosage": default_dosage, "frequency": "daily", "start_date": ts}
                )
                committed_nodes.append({"type": "Medication", "name": std_name, "codes": codes})
                committed_rels.append({"type": "TAKES", "target": std_name, "dosage": default_dosage})

            elif link_res.entity_type == "Symptom":
                symp = SymptomNode(
                    symptom_id=f"S-{abs(hash(std_name)) % 1000}",
                    name=std_name,
                    severity_scale="1-10"
                )
                self.graph.memory_engine.add_symptom(symp)
                self.graph.memory_engine.add_relationship(
                    source_id=p_node_id,
                    target_id=f"Symptom:{std_name}",
                    rel_type="PRESENTS_WITH",
                    properties={"onset_date": ts, "severity": "moderate"}
                )
                committed_nodes.append({"type": "Symptom", "name": std_name, "codes": codes})
                committed_rels.append({"type": "PRESENTS_WITH", "target": std_name})

            elif link_res.entity_type == "Observation":
                obs = ObservationNode(
                    lab_id=f"L-{abs(hash(std_name)) % 1000}",
                    test_name=std_name,
                    loinc_code=codes.get("loinc_code", "0000-0"),
                    value=f"1.0 {link_res.metadata.get('unit', '')}"
                )
                self.graph.memory_engine.add_observation(obs)
                self.graph.memory_engine.add_relationship(
                    source_id=p_node_id,
                    target_id=f"Observation:L-{abs(hash(std_name)) % 1000}",
                    rel_type="HAS_OBSERVATION",
                    properties={"test_date": ts, "flag": "normal"}
                )
                committed_nodes.append({"type": "Observation", "name": std_name, "codes": codes})
                committed_rels.append({"type": "HAS_OBSERVATION", "target": std_name})

        return ETLIngestResult(
            patient_id=patient_id,
            document_type=document_type,
            chunks_created=len(chunks),
            extracted_entities_count=len(entities),
            committed_nodes=committed_nodes,
            committed_relationships=committed_rels,
            rejected_entities=rejected
        )


clinical_etl_pipeline = ClinicalETLPipeline()
