"""
LangGraph Multi-Agent Workflow Engine for Clinical Decision Support.
Orchestrates NER extraction, Vector Retrieval, Cypher Generation, Safety Guardrail Verification,
and Clinical Synthesis into a compiled StateGraph.
"""

import logging
from typing import Dict, Any, List
from langgraph.graph import StateGraph, START, END

from clinical_graphrag.schemas.agent_state import (
    ClinicalAgentState,
    ClinicalQueryRequest,
    ClinicalQueryResponse,
)
from clinical_graphrag.agent.tools import (
    ner_tool,
    semantic_search_tool,
    cypher_generation_tool,
    clinical_synthesis_tool,
)

logger = logging.getLogger(__name__)


# =====================================================================
# Node Definitions
# =====================================================================

def ner_node(state: ClinicalAgentState) -> Dict[str, Any]:
    """Step 1: Clinical NER extraction from user prompt."""
    query = state["query"]
    entities = ner_tool(query)
    logger.info("NER Node extracted entities: %s", entities)
    return {"extracted_entities": entities}


def vector_retrieval_node(state: ClinicalAgentState) -> Dict[str, Any]:
    """Step 2: Scoped patient vector retrieval from unstructured clinical notes."""
    query = state["query"]
    patient_id = state["patient_id"]
    chunks = semantic_search_tool(query=query, patient_id=patient_id, top_k=3)
    logger.info("Vector Retrieval Node retrieved %d chunks for patient %s", len(chunks), patient_id)
    return {"vector_context": chunks}


def graph_retrieval_node(state: ClinicalAgentState) -> Dict[str, Any]:
    """Step 3: Schema-constrained Cypher generation and graph path retrieval."""
    query = state["query"]
    patient_id = state["patient_id"]
    entities = state.get("extracted_entities", [])
    cypher_query, paths = cypher_generation_tool(query, patient_id, entities)
    logger.info("Graph Retrieval Node executed Cypher and found %d paths", len(paths))
    return {"graph_context": paths}


def safety_evaluation_node(state: ClinicalAgentState) -> Dict[str, Any]:
    """Step 4: Safety guardrail check for contraindications and high-risk interactions."""
    graph_context = state.get("graph_context", [])
    has_contraindication = any(
        ("CONTRAINDICATES" in path) or ("INTERACTS_WITH" in path and "risk_level: 'high'" in path)
        for path in graph_context
    )
    logger.info("Safety Evaluation Node contraindications_flagged=%s", has_contraindication)
    return {"contraindications_flagged": has_contraindication}


def clinical_synthesis_node(state: ClinicalAgentState) -> Dict[str, Any]:
    """Step 5: Synthesis of final clinical decision support response."""
    response = clinical_synthesis_tool(state)
    logger.info("Clinical Synthesis Node produced final response.")
    return {"final_response": response, "draft_response": response}


# =====================================================================
# Workflow Graph Construction
# =====================================================================

def build_clinical_graphrag_workflow() -> StateGraph:
    """Builds and compiles the multi-agent clinical decision support graph."""
    workflow = StateGraph(ClinicalAgentState)

    # Register nodes
    workflow.add_node("ner_extraction", ner_node)
    workflow.add_node("vector_retrieval", vector_retrieval_node)
    workflow.add_node("graph_retrieval", graph_retrieval_node)
    workflow.add_node("safety_evaluation", safety_evaluation_node)
    workflow.add_node("clinical_synthesis", clinical_synthesis_node)

    # Define linear execution flow with guardrails
    workflow.add_edge(START, "ner_extraction")
    workflow.add_edge("ner_extraction", "vector_retrieval")
    workflow.add_edge("vector_retrieval", "graph_retrieval")
    workflow.add_edge("graph_retrieval", "safety_evaluation")
    workflow.add_edge("safety_evaluation", "clinical_synthesis")
    workflow.add_edge("clinical_synthesis", END)

    return workflow.compile()


# Compiled singleton workflow
clinical_workflow_app = build_clinical_graphrag_workflow()


def run_clinical_agent(patient_id: str, query: str) -> ClinicalQueryResponse:
    """
    Main orchestration entry point: executes LangGraph clinical decision workflow.
    """
    initial_state: ClinicalAgentState = {
        "query": query,
        "patient_id": patient_id,
        "extracted_entities": [],
        "vector_context": [],
        "graph_context": [],
        "contraindications_flagged": False,
        "draft_response": "",
        "final_response": ""
    }

    final_state = clinical_workflow_app.invoke(initial_state)

    # Format into structured response
    cited_contra_paths = [p for p in final_state["graph_context"] if "CONTRAINDICATES" in p or "INTERACTS_WITH" in p or "TREATS" in p]
    if not cited_contra_paths:
        cited_contra_paths = final_state["graph_context"]

    return ClinicalQueryResponse(
        patient_id=final_state["patient_id"],
        query=final_state["query"],
        extracted_entities=final_state["extracted_entities"],
        contraindications_flagged=final_state["contraindications_flagged"],
        cited_graph_paths=cited_contra_paths,
        vector_evidence=final_state["vector_context"],
        final_recommendation=final_state["final_response"],
        workflow_steps=[
            {"step": "NER Extraction", "entities": final_state["extracted_entities"]},
            {"step": "Vector Retrieval", "chunks_count": len(final_state["vector_context"])},
            {"step": "Graph Context Retrieval", "paths_count": len(final_state["graph_context"])},
            {"step": "Safety Guardrail Check", "contraindications_flagged": final_state["contraindications_flagged"]},
            {"step": "Clinical Synthesis", "status": "Completed"}
        ]
    )
