"""
In-Memory Clinical Graph Engine.
High-fidelity graph store implementing exact schema models and Cypher-compatible
traversals for zero-dependency execution and offline validation.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple, Set
import networkx as nx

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
)

logger = logging.getLogger(__name__)


class MemoryGraphEngine:
    """
    MultiDiGraph implementation honoring the exact Clinical Graph Schema.
    """

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        # Node indices by key
        self.patients: Dict[str, PatientNode] = {}
        self.conditions: Dict[str, ConditionNode] = {}
        self.medications: Dict[str, MedicationNode] = {}
        self.symptoms: Dict[str, SymptomNode] = {}
        self.observations: Dict[str, ObservationNode] = {}

    def clear(self):
        self.graph.clear()
        self.patients.clear()
        self.conditions.clear()
        self.medications.clear()
        self.symptoms.clear()
        self.observations.clear()

    # -------------------------------------------------------------
    # Node Insertion
    # -------------------------------------------------------------
    def add_patient(self, patient: PatientNode) -> str:
        node_id = f"Patient:{patient.patient_id}"
        self.patients[patient.patient_id] = patient
        self.graph.add_node(
            node_id,
            label="Patient",
            id=patient.patient_id,
            data=patient.model_dump()
        )
        return node_id

    def add_condition(self, condition: ConditionNode) -> str:
        node_id = f"Condition:{condition.name}"
        self.conditions[condition.name] = condition
        self.graph.add_node(
            node_id,
            label="Condition",
            id=condition.condition_id,
            name=condition.name,
            data=condition.model_dump()
        )
        return node_id

    def add_medication(self, medication: MedicationNode) -> str:
        node_id = f"Medication:{medication.name}"
        self.medications[medication.name] = medication
        self.graph.add_node(
            node_id,
            label="Medication",
            id=medication.drug_id,
            name=medication.name,
            data=medication.model_dump()
        )
        return node_id

    def add_symptom(self, symptom: SymptomNode) -> str:
        node_id = f"Symptom:{symptom.name}"
        self.symptoms[symptom.name] = symptom
        self.graph.add_node(
            node_id,
            label="Symptom",
            id=symptom.symptom_id,
            name=symptom.name,
            data=symptom.model_dump()
        )
        return node_id

    def add_observation(self, observation: ObservationNode) -> str:
        node_id = f"Observation:{observation.lab_id}"
        self.observations[observation.lab_id] = observation
        self.graph.add_node(
            node_id,
            label="Observation",
            id=observation.lab_id,
            name=observation.test_name,
            data=observation.model_dump()
        )
        return node_id

    # -------------------------------------------------------------
    # Relationship Insertion
    # -------------------------------------------------------------
    def add_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        properties: Optional[Dict[str, Any]] = None
    ):
        """Adds a directed typed relationship with properties."""
        props = properties or {}
        self.graph.add_edge(source_id, target_id, key=rel_type, rel_type=rel_type, **props)

    # -------------------------------------------------------------
    # Clinical Traversal Queries
    # -------------------------------------------------------------
    def get_patient_profile(self, patient_id: str) -> Optional[Dict[str, Any]]:
        patient = self.patients.get(patient_id)
        if not patient:
            return None

        p_node = f"Patient:{patient_id}"
        profile: Dict[str, Any] = {
            "patient": patient.model_dump(),
            "conditions": [],
            "medications": [],
            "symptoms": [],
            "observations": []
        }

        if p_node not in self.graph:
            return profile

        for _, target, edge_data in self.graph.out_edges(p_node, data=True):
            rel = edge_data.get("rel_type")
            target_data = self.graph.nodes[target]
            label = target_data.get("label")
            data = target_data.get("data", {})

            if rel == "HAS_CONDITION":
                profile["conditions"].append({
                    "condition": data,
                    "diagnosis_date": edge_data.get("diagnosis_date"),
                    "status": edge_data.get("status")
                })
            elif rel == "TAKES":
                profile["medications"].append({
                    "medication": data,
                    "dosage": edge_data.get("dosage"),
                    "frequency": edge_data.get("frequency"),
                    "start_date": edge_data.get("start_date")
                })
            elif rel == "PRESENTS_WITH":
                profile["symptoms"].append({
                    "symptom": data,
                    "onset_date": edge_data.get("onset_date"),
                    "severity": edge_data.get("severity")
                })
            elif rel == "HAS_OBSERVATION":
                profile["observations"].append({
                    "observation": data,
                    "test_date": edge_data.get("test_date"),
                    "flag": edge_data.get("flag")
                })

        return profile

    def find_contraindications(self, patient_id: str, medication_name: str) -> List[Dict[str, Any]]:
        """
        Evaluates if proposed medication contraindicates any condition the patient has.
        (m:Medication)-[:CONTRAINDICATES]->(c:Condition)<-[:HAS_CONDITION]-(p:Patient)
        """
        contraindications = []
        med_node = f"Medication:{medication_name}"

        # If medication is not registered as a node, check case-insensitive match
        if med_node not in self.graph:
            for n in self.graph.nodes:
                if self.graph.nodes[n].get("label") == "Medication" and self.graph.nodes[n].get("name", "").lower() == medication_name.lower():
                    med_node = n
                    break

        if med_node not in self.graph:
            return contraindications

        # Find all conditions contra-indicated by this medication
        contraindicated_targets = {}
        for _, target, edge_data in self.graph.out_edges(med_node, data=True):
            if edge_data.get("rel_type") == "CONTRAINDICATES":
                contraindicated_targets[target] = edge_data

        # Check patient's active conditions
        p_node = f"Patient:{patient_id}"
        if p_node in self.graph:
            for _, p_cond, edge_data in self.graph.out_edges(p_node, data=True):
                if edge_data.get("rel_type") == "HAS_CONDITION" and edge_data.get("status") == "active":
                    if p_cond in contraindicated_targets:
                        c_edge = contraindicated_targets[p_cond]
                        cond_data = self.graph.nodes[p_cond].get("data", {})
                        med_data = self.graph.nodes[med_node].get("data", {})
                        path_str = (
                            f"(Medication:{med_data.get('name')})-[:CONTRAINDICATES {{"
                            f"severity: '{c_edge.get('severity')}', "
                            f"mechanism: '{c_edge.get('mechanism')}'}}]->"
                            f"(Condition:{cond_data.get('name')})"
                        )
                        contraindications.append({
                            "path": path_str,
                            "medication": med_data.get("name"),
                            "condition": cond_data.get("name"),
                            "severity": c_edge.get("severity"),
                            "mechanism": c_edge.get("mechanism"),
                            "evidence": f"Patient {patient_id} has active {cond_data.get('name')}"
                        })

        return contraindications

    def find_drug_interactions(self, patient_id: str, proposed_medication_name: str) -> List[Dict[str, Any]]:
        """
        Evaluates if proposed medication interacts with any medication the patient currently TAKES.
        (m1:Medication)-[:INTERACTS_WITH]-(m2:Medication)<-[:TAKES]-(p:Patient)
        """
        interactions = []
        med_node = f"Medication:{proposed_medication_name}"

        if med_node not in self.graph:
            for n in self.graph.nodes:
                if self.graph.nodes[n].get("label") == "Medication" and self.graph.nodes[n].get("name", "").lower() == proposed_medication_name.lower():
                    med_node = n
                    break

        if med_node not in self.graph:
            return interactions

        # Current patient medications
        p_node = f"Patient:{patient_id}"
        patient_meds = set()
        if p_node in self.graph:
            for _, target, edge_data in self.graph.out_edges(p_node, data=True):
                if edge_data.get("rel_type") == "TAKES":
                    patient_meds.add(target)

        # Check interaction edges both directions
        for current_med in patient_meds:
            # Check med_node -> current_med
            if self.graph.has_edge(med_node, current_med):
                for _, _, edge_data in self.graph.edges(med_node, data=True):
                    if edge_data.get("rel_type") == "INTERACTS_WITH":
                        m1_data = self.graph.nodes[med_node].get("data", {})
                        m2_data = self.graph.nodes[current_med].get("data", {})
                        path_str = (
                            f"(Medication:{m1_data.get('name')})-[:INTERACTS_WITH {{"
                            f"risk_level: '{edge_data.get('risk_level')}', "
                            f"description: '{edge_data.get('description')}'}}]->"
                            f"(Medication:{m2_data.get('name')})"
                        )
                        interactions.append({
                            "path": path_str,
                            "medication_1": m1_data.get("name"),
                            "medication_2": m2_data.get("name"),
                            "risk_level": edge_data.get("risk_level"),
                            "description": edge_data.get("description")
                        })
            # Check current_med -> med_node
            if self.graph.has_edge(current_med, med_node):
                for _, _, edge_data in self.graph.edges(current_med, data=True):
                    if edge_data.get("rel_type") == "INTERACTS_WITH":
                        m1_data = self.graph.nodes[current_med].get("data", {})
                        m2_data = self.graph.nodes[med_node].get("data", {})
                        path_str = (
                            f"(Medication:{m1_data.get('name')})-[:INTERACTS_WITH {{"
                            f"risk_level: '{edge_data.get('risk_level')}', "
                            f"description: '{edge_data.get('description')}'}}]->"
                            f"(Medication:{m2_data.get('name')})"
                        )
                        interactions.append({
                            "path": path_str,
                            "medication_1": m1_data.get("name"),
                            "medication_2": m2_data.get("name"),
                            "risk_level": edge_data.get("risk_level"),
                            "description": edge_data.get("description")
                        })

        return interactions

    def find_safe_treatments(self, patient_id: str, condition_name: str) -> List[Dict[str, Any]]:
        """
        Executes treatment search constrained with:
        NOT EXISTS { (m)-[:CONTRAINDICATES]->(c) } where c is an active condition of the patient.
        """
        cond_node = f"Condition:{condition_name}"
        if cond_node not in self.graph:
            for n in self.graph.nodes:
                if self.graph.nodes[n].get("label") == "Condition" and self.graph.nodes[n].get("name", "").lower() == condition_name.lower():
                    cond_node = n
                    break

        if cond_node not in self.graph:
            return []

        # Find all candidate medications that TREAT this condition
        candidate_treatments = []
        for src, _, edge_data in self.graph.in_edges(cond_node, data=True):
            if edge_data.get("rel_type") == "TREATS":
                med_data = self.graph.nodes[src].get("data", {})
                candidate_treatments.append({
                    "med_node": src,
                    "med_data": med_data,
                    "treatment_edge": edge_data
                })

        # Fetch all patient active conditions
        p_node = f"Patient:{patient_id}"
        patient_active_conditions = set()
        if p_node in self.graph:
            for _, c_target, edge_data in self.graph.out_edges(p_node, data=True):
                if edge_data.get("rel_type") == "HAS_CONDITION" and edge_data.get("status") == "active":
                    patient_active_conditions.add(c_target)

        safe_treatments = []
        for item in candidate_treatments:
            src_node = item["med_node"]
            # Check NOT EXISTS { (m)-[:CONTRAINDICATES]->(c) } for any patient active condition
            has_contraindication = False
            for _, c_target, c_edge in self.graph.out_edges(src_node, data=True):
                if c_edge.get("rel_type") == "CONTRAINDICATES" and c_target in patient_active_conditions:
                    has_contraindication = True
                    break

            if not has_contraindication:
                med_name = item["med_data"].get("name")
                c_name = self.graph.nodes[cond_node].get("name", condition_name)
                t_edge = item["treatment_edge"]
                path_str = (
                    f"(Medication:{med_name})-[:TREATS {{"
                    f"efficacy_rating: '{t_edge.get('efficacy_rating')}', "
                    f"evidence_level: '{t_edge.get('evidence_level')}'}}]->"
                    f"(Condition:{c_name})"
                )
                safe_treatments.append({
                    "medication": med_name,
                    "condition": c_name,
                    "efficacy_rating": t_edge.get("efficacy_rating"),
                    "evidence_level": t_edge.get("evidence_level"),
                    "path": path_str
                })

        return safe_treatments


memory_graph = MemoryGraphEngine()
