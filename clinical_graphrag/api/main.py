"""
FastAPI REST Service for Clinical GraphRAG.
Exposes endpoints for clinical decision queries, note ingestion ETL,
patient graph profiles, and medical ontology exploration.
"""

from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from clinical_graphrag.config import settings
from clinical_graphrag.schemas.agent_state import (
    ClinicalQueryRequest,
    ClinicalQueryResponse,
)
from clinical_graphrag.schemas.graph_schema import GRAPH_SCHEMA_METADATA
from clinical_graphrag.schemas.vector_schema import ClinicalDocumentType
from clinical_graphrag.graph.graph_service import graph_service
from clinical_graphrag.etl.pipeline import clinical_etl_pipeline, ETLIngestResult
from clinical_graphrag.ontology.entity_linker import entity_linker
from clinical_graphrag.ontology.ontologies import (
    CONDITIONS_ONTOLOGY,
    MEDICATIONS_ONTOLOGY,
    SYMPTOMS_ONTOLOGY,
    OBSERVATIONS_ONTOLOGY,
)
from clinical_graphrag.agent.workflow import run_clinical_agent

app = FastAPI(
    title=settings.APP_NAME,
    description="Clinical GraphRAG System with Strict Knowledge Graph, Vector, Ontology, and Multi-Agent Metadata Foundations",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngestDocumentRequest(BaseModel):
    patient_id: str = Field(..., description="Target patient ID (e.g., P-98765)")
    document_type: ClinicalDocumentType = Field(..., description="Category of clinical note")
    text: str = Field(..., description="Unstructured clinical note text")
    timestamp: Optional[str] = Field(None, description="Clinical event date (YYYY-MM-DD)")


@app.get("/", tags=["System"])
def root():
    return {
        "system": settings.APP_NAME,
        "version": "1.0.0",
        "graph_backend": "Neo4j" if graph_service.is_using_neo4j else "High-Fidelity In-Memory Graph Engine",
        "entity_linking_threshold": settings.CONFIDENCE_THRESHOLD,
        "docs_url": "/docs",
        "endpoints": [
            "/api/query",
            "/api/patient/{patient_id}",
            "/api/ingest",
            "/api/ontology/search",
            "/api/schema"
        ]
    }


@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "neo4j_connected": graph_service.is_using_neo4j,
        "active_patients": list(graph_service.memory_engine.patients.keys()),
        "conditions_registered": len(CONDITIONS_ONTOLOGY),
        "medications_registered": len(MEDICATIONS_ONTOLOGY)
    }


@app.get("/api/schema", tags=["Metadata Blueprint"])
def get_graph_schema():
    """Returns the strict Knowledge Graph Schema Metadata (Neo4j)."""
    return {
        "schema_metadata": GRAPH_SCHEMA_METADATA,
        "constraints": [
            "Patient.patient_id UNIQUE",
            "Condition.condition_id UNIQUE",
            "Medication.drug_id UNIQUE",
            "Symptom.symptom_id UNIQUE",
            "Observation.lab_id UNIQUE"
        ],
        "vector_metadata": {
            "required_fields": ["patient_id", "document_type", "timestamp"],
            "chunk_size_tokens": "512 to 1024",
            "overlap_tokens": 100
        },
        "etl_rules": {
            "confidence_threshold": "> 0.85 before committing to Neo4j",
            "ner_tags": settings.EXTRACTION_ENTITIES
        }
    }


@app.post("/api/query", response_model=ClinicalQueryResponse, tags=["Clinical Multi-Agent"])
def query_clinical_decision_support(request: ClinicalQueryRequest):
    """
    Executes LangGraph multi-agent orchestration for clinical decision support.
    Verifies safety, contraindications, and cites exact knowledge graph paths.
    """
    try:
        response = run_clinical_agent(patient_id=request.patient_id, query=request.query)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Clinical decision support pipeline error: {str(e)}"
        )


@app.get("/api/patient/{patient_id}", tags=["Patient Profiles"])
def get_patient_profile(patient_id: str):
    """Retrieves patient node and all connected conditions, medications, symptoms, and labs."""
    profile = graph_service.get_patient_profile(patient_id)
    if not profile:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient with ID '{patient_id}' not found in knowledge graph."
        )
    return profile


@app.post("/api/ingest", response_model=ETLIngestResult, tags=["Data Processing Pipeline"])
def ingest_clinical_note(request: IngestDocumentRequest):
    """
    ETL Pipeline: Chunks note for vector DB, extracts clinical NER tags,
    and commits linked nodes to Neo4j only if confidence score > 0.85.
    """
    try:
        result = clinical_etl_pipeline.process_document(
            text=request.text,
            patient_id=request.patient_id,
            document_type=request.document_type,
            timestamp=request.timestamp
        )
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"ETL ingestion failed: {str(e)}"
        )


@app.get("/api/ontology/search", tags=["Medical Ontology"])
def search_medical_ontologies(
    query: str = Query(..., description="Medical term (e.g. 'AFib', 'Lisinopril', 'Creatinine')"),
    entity_type: Optional[str] = Query(None, description="Condition, Medication, Symptom, or Observation")
):
    """
    Searches standard medical classification systems (SNOMED CT, ICD-10, RxNorm, LOINC)
    and tests linking confidence against the > 0.85 threshold.
    """
    result = entity_linker.link_entity(query, entity_type)
    return {
        "query": query,
        "entity_type": result.entity_type,
        "standard_name": result.standard_name,
        "confidence_score": result.confidence_score,
        "passes_threshold_0_85": result.is_linked,
        "ontology_codes": result.ontology_codes,
        "metadata": result.metadata
    }


# =====================================================================
# Real-Time Streaming Ingestion Endpoints (PySpark & GraphDB)
# =====================================================================

@app.post("/api/streaming/push", tags=["Streaming Ingestion"])
def push_streaming_event(event: IngestDocumentRequest):
    """
    Pushes an unstructured clinical note into the real-time streaming pipeline.
    The streaming micro-batch runner will pick it up and ingest into Neo4j / GraphDB.
    """
    from clinical_graphrag.etl.streaming import streaming_engine, ClinicalStreamEvent
    stream_event = ClinicalStreamEvent(
        patient_id=event.patient_id,
        document_type=event.document_type,
        text=event.text,
        timestamp=event.timestamp or ""
    )
    file_path = streaming_engine.push_event(stream_event)
    # Process micro-batch immediately
    results = streaming_engine.process_micro_batch_files()
    return {
        "status": "pushed_and_processed",
        "event_id": stream_event.event_id,
        "stream_file": file_path,
        "batch_results": results,
        "current_metrics": streaming_engine.get_metrics()
    }


@app.get("/api/streaming/status", tags=["Streaming Ingestion"])
def get_streaming_status():
    """Retrieves real-time streaming ingestion metrics and checkpoint status."""
    from clinical_graphrag.etl.streaming import streaming_engine
    return streaming_engine.get_metrics()


@app.post("/api/streaming/start", tags=["Streaming Ingestion"])
def start_streaming_worker():
    """Starts the continuous background micro-batch streaming worker."""
    from clinical_graphrag.etl.streaming import streaming_engine
    streaming_engine.start_streaming()
    return {"status": "started", "metrics": streaming_engine.get_metrics()}


@app.post("/api/streaming/stop", tags=["Streaming Ingestion"])
def stop_streaming_worker():
    """Stops the continuous background micro-batch streaming worker."""
    from clinical_graphrag.etl.streaming import streaming_engine
    streaming_engine.stop_streaming()
    return {"status": "stopped", "metrics": streaming_engine.get_metrics()}


@app.get("/api/streaming/pyspark-script", tags=["Streaming Ingestion"])
def get_pyspark_streaming_script():
    """Returns the production PySpark Structured Streaming job script for cluster execution."""
    from clinical_graphrag.etl.streaming import PYSPARK_STRUCTURED_STREAMING_SCRIPT
    return {
        "framework": "PySpark Structured Streaming + Spark NLP + Neo4j Spark Connector",
        "script": PYSPARK_STRUCTURED_STREAMING_SCRIPT
    }
