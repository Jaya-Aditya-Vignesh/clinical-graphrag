"""
Test Multi-Agent LangGraph Workflow.
Verifies ClinicalAgentState lifecycle, safety flagging, and path citation.
"""

import pytest
from clinical_graphrag.agent.workflow import run_clinical_agent


def test_agent_workflow_contraindication_flagging():
    # Query inquiring about prescribing Warfarin to P-98765
    result = run_clinical_agent(
        patient_id="P-98765",
        query="Can we prescribe Warfarin to treat patient P-98765 for Atrial Fibrillation?"
    )

    assert result.patient_id == "P-98765"
    assert result.contraindications_flagged is True
    assert "Warfarin" in result.extracted_entities
    
    # Must cite the exact contraindication path
    assert any("CONTRAINDICATES" in path for path in result.cited_graph_paths)
    assert "UNSAFE" in result.final_recommendation


def test_agent_workflow_safe_query():
    # Query inquiring about safe AFib treatment
    result = run_clinical_agent(
        patient_id="P-98765",
        query="What is a safe treatment for Atrial Fibrillation?"
    )

    assert result.patient_id == "P-98765"
    assert "Atrial Fibrillation" in result.extracted_entities
    # Must list safe alternatives adhering to NOT EXISTS CONTRAINDICATES
    assert any("Metoprolol" in path or "Apixaban" in path for path in result.cited_graph_paths)
    assert "SAFE" in result.final_recommendation
