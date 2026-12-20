"""
Unified Clinical Graph Service.
Provides seamless execution layer across Neo4j and high-fidelity MemoryGraph.
"""

import logging
from typing import Dict, Any, List, Optional
from clinical_graphrag.config import settings
from clinical_graphrag.graph.neo4j_client import Neo4jClient
from clinical_graphrag.graph.memory_graph import memory_graph, MemoryGraphEngine
from clinical_graphrag.graph.seed_data import seed_knowledge_graph

logger = logging.getLogger(__name__)


class ClinicalGraphService:
    def __init__(self):
        self.neo4j_client = Neo4jClient()
        self.memory_engine = memory_graph
        self._using_neo4j = False

        # Attempt connection to live Neo4j
        if self.neo4j_client.connect():
            self._using_neo4j = True
            logger.info("ClinicalGraphService running on live Neo4j instance.")
        else:
            self._using_neo4j = False
            logger.info("ClinicalGraphService running on high-fidelity in-memory Graph engine.")
            # Seed in-memory graph
            seed_knowledge_graph(self.memory_engine)

    @property
    def is_using_neo4j(self) -> bool:
        return self._using_neo4j and self.neo4j_client.is_connected

    def get_patient_profile(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves patient node and all connected conditions, medications, symptoms, and labs."""
        if self.is_using_neo4j:
            cypher = """
            MATCH (p:Patient {patient_id: $patient_id})
            OPTIONAL MATCH (p)-[r_c:HAS_CONDITION]->(c:Condition)
            OPTIONAL MATCH (p)-[r_m:TAKES]->(m:Medication)
            OPTIONAL MATCH (p)-[r_s:PRESENTS_WITH]->(s:Symptom)
            OPTIONAL MATCH (p)-[r_o:HAS_OBSERVATION]->(o:Observation)
            RETURN p, 
                   collect(DISTINCT {condition: c, status: r_c.status, diagnosis_date: r_c.diagnosis_date}) AS conditions,
                   collect(DISTINCT {medication: m, dosage: r_m.dosage, frequency: r_m.frequency, start_date: r_m.start_date}) AS medications,
                   collect(DISTINCT {symptom: s, severity: r_s.severity, onset_date: r_s.onset_date}) AS symptoms,
                   collect(DISTINCT {observation: o, flag: r_o.flag, test_date: r_o.test_date}) AS observations
            """
            res = self.neo4j_client.execute_query(cypher, {"patient_id": patient_id})
            if res and res[0].get("p"):
                record = res[0]
                return {
                    "patient": record["p"],
                    "conditions": [c for c in record.get("conditions", []) if c.get("condition")],
                    "medications": [m for m in record.get("medications", []) if m.get("medication")],
                    "symptoms": [s for s in record.get("symptoms", []) if s.get("symptom")],
                    "observations": [o for o in record.get("observations", []) if o.get("observation")],
                }
            return None
        else:
            return self.memory_engine.get_patient_profile(patient_id)

    def find_contraindications(self, patient_id: str, medication_name: str) -> List[Dict[str, Any]]:
        """
        Traverses:
        (m:Medication {name: $med})-[:CONTRAINDICATES]->(c:Condition)<-[:HAS_CONDITION {status: 'active'}]-(p:Patient {patient_id: $pid})
        """
        if self.is_using_neo4j:
            cypher = """
            MATCH (m:Medication)
            WHERE toLower(m.name) = toLower($medication_name)
            MATCH (m)-[contra:CONTRAINDICATES]->(c:Condition)<-[has:HAS_CONDITION {status: 'active'}]-(p:Patient {patient_id: $patient_id})
            RETURN m.name AS medication,
                   c.name AS condition,
                   contra.severity AS severity,
                   contra.mechanism AS mechanism,
                   '(Medication:' + m.name + ')-[:CONTRAINDICATES {severity: \"' + contra.severity + '\", mechanism: \"' + contra.mechanism + '\"}]->(Condition:' + c.name + ')' AS path
            """
            records = self.neo4j_client.execute_query(cypher, {
                "patient_id": patient_id,
                "medication_name": medication_name
            })
            return records
        else:
            return self.memory_engine.find_contraindications(patient_id, medication_name)

    def find_drug_interactions(self, patient_id: str, medication_name: str) -> List[Dict[str, Any]]:
        """
        Traverses:
        (m1:Medication)-[:INTERACTS_WITH]-(m2:Medication)<-[:TAKES]-(p:Patient {patient_id: $pid})
        """
        if self.is_using_neo4j:
            cypher = """
            MATCH (m1:Medication)
            WHERE toLower(m1.name) = toLower($medication_name)
            MATCH (p:Patient {patient_id: $patient_id})-[:TAKES]->(m2:Medication)
            MATCH (m1)-[inter:INTERACTS_WITH]-(m2)
            RETURN m1.name AS medication_1,
                   m2.name AS medication_2,
                   inter.risk_level AS risk_level,
                   inter.description AS description,
                   '(Medication:' + m1.name + ')-[:INTERACTS_WITH {risk_level: \"' + inter.risk_level + '\", description: \"' + inter.description + '\"}]->(Medication:' + m2.name + ')' AS path
            """
            return self.neo4j_client.execute_query(cypher, {
                "patient_id": patient_id,
                "medication_name": medication_name
            })
        else:
            return self.memory_engine.find_drug_interactions(patient_id, medication_name)

    def find_safe_treatments(self, patient_id: str, condition_name: str) -> List[Dict[str, Any]]:
        """
        Executes treatment search constrained with:
        NOT EXISTS { (m)-[:CONTRAINDICATES]->(c) }
        where c is an active condition of the patient.
        """
        if self.is_using_neo4j:
            cypher = """
            MATCH (c_target:Condition)
            WHERE toLower(c_target.name) = toLower($condition_name)
            MATCH (m:Medication)-[t:TREATS]->(c_target)
            WHERE NOT EXISTS {
                MATCH (p:Patient {patient_id: $patient_id})-[:HAS_CONDITION {status: 'active'}]->(c_active:Condition)
                WHERE (m)-[:CONTRAINDICATES]->(c_active)
            }
            RETURN m.name AS medication,
                   c_target.name AS condition,
                   t.efficacy_rating AS efficacy_rating,
                   t.evidence_level AS evidence_level,
                   '(Medication:' + m.name + ')-[:TREATS {efficacy_rating: \"' + t.efficacy_rating + '\", evidence_level: \"' + t.evidence_level + '\"}]->(Condition:' + c_target.name + ')' AS path
            """
            return self.neo4j_client.execute_query(cypher, {
                "patient_id": patient_id,
                "condition_name": condition_name
            })
        else:
            return self.memory_engine.find_safe_treatments(patient_id, condition_name)


graph_service = ClinicalGraphService()
