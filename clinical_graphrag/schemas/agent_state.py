"""
Agent State Definition for Multi-Agent Clinical GraphRAG Workflow (LangGraph).
Matches the exact TypedDict specified in Section 5 of the metadata blueprint.
"""

from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field


class ClinicalAgentState(TypedDict):
    """
    Core state for LangGraph multi-agent orchestration.
    Maintains clinical query, patient scope, extracted NER entities, retrieved contexts,
    contraindication safety flag, and synthesized responses.
    """
    query: str
    patient_id: str
    extracted_entities: List[str]
    vector_context: List[str]        # Retrieved unstructured chunks
    graph_context: List[str]         # Retrieved Cypher paths (e.g., Drug-CONTRAINDICATES-Disease)
    contraindications_flagged: bool 
    draft_response: str
    final_response: str


class ClinicalQueryRequest(BaseModel):
    """
    API payload for querying the Clinical GraphRAG system.
    """
    patient_id: str = Field(..., description="Target patient ID (e.g., P-98765)")
    query: str = Field(..., description="Clinical inquiry or prescription evaluation question")


class GraphPathEvidence(BaseModel):
    """
    Structured representation of a graph path cited during clinical decision support.
    """
    source_node: str
    relationship: str
    target_node: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    is_contraindication: bool = False
    is_interaction: bool = False


class ClinicalQueryResponse(BaseModel):
    """
    Comprehensive output of the multi-agent clinical decision support pipeline.
    """
    patient_id: str
    query: str
    extracted_entities: List[str]
    contraindications_flagged: bool
    cited_graph_paths: List[str]
    vector_evidence: List[str]
    final_recommendation: str
    workflow_steps: List[Dict[str, Any]] = Field(default_factory=list)
