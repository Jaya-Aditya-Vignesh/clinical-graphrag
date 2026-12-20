# Clinical GraphRAG Architecture & Decision Support System

A production-grade Clinical Graph Retrieval-Augmented Generation (GraphRAG) system constructed with a strict metadata foundation spanning **Neo4j graph schema**, **pgvector scoped storage**, **authoritative medical ontologies (SNOMED CT, ICD-10, RxNorm, LOINC)**, **PySpark & Clinical NER ETL pipelines**, and a **LangGraph multi-agent clinical decision support engine**.

---

## 🏛️ Architecture Overview

```
                                      +-----------------------------+
                                      |    Clinical User Query      |
                                      +--------------+--------------+
                                                     |
                                                     v
                                      +-----------------------------+
                                      |   1. Clinical NER Tool      |
                                      | (PROBLEM, DRUG, TEST, etc.) |
                                      +--------------+--------------+
                                                     |
                         +---------------------------+---------------------------+
                         |                                                       |
                         v                                                       v
         +-------------------------------+                       +-------------------------------+
         |    2. Semantic Search Tool    |                       | 3. Cypher Generation Tool     |
         | (pgvector / Scoped Embedding) |                       | (Schema Constrained / Neo4j)  |
         |  patient_id == target_patient |                       | NOT EXISTS { (m)-[:CONTRA]-> }|
         +---------------+---------------+                       +---------------+---------------+
                         |                                                       |
                         | [Unstructured Vector Chunks]                          | [Structured Graph Paths]
                         +---------------------------+---------------------------+
                                                     |
                                                     v
                                      +-----------------------------+
                                      | 4. Safety Guardrail Check   |
                                      |  [:CONTRAINDICATES] /       |
                                      |  [:INTERACTS_WITH] Check    |
                                      +--------------+--------------+
                                                     |
                                                     v
                                      +-----------------------------+
                                      | 5. Clinical Synthesis Node  |
                                      | - Exact Graph Path Citation |
                                      | - SAFE / UNSAFE Verdict     |
                                      | - Corroborating Notes       |
                                      +-----------------------------+
```

---

## 📋 Blueprint Implementation Map

### 1. Knowledge Graph Schema Metadata (Neo4j)
Defined in [`clinical_graphrag/schemas/graph_schema.py`](file:///d:/GraphRAG/clinical_graphrag/schemas/graph_schema.py):

* **Node Labels & Core Properties:**
  * `Patient`: `patient_id`, `age`, `gender`, `blood_type` (e.g. `P-98765`, `45`, `M`, `O+`)
  * `Condition`: `condition_id`, `name`, `icd10_code`, `snomed_cid` (e.g. `C-102`, `Atrial Fibrillation`, `I48.91`, `49436004`)
  * `Medication`: `drug_id`, `name`, `rxnorm_code`, `class` (e.g. `D-404`, `Lisinopril`, `29046`, `ACE Inhibitor`)
  * `Symptom`: `symptom_id`, `name`, `severity_scale` (e.g. `S-005`, `Migraine`, `1-10`)
  * `Observation`: `lab_id`, `test_name`, `loinc_code`, `value` (e.g. `L-88`, `Creatinine`, `2160-0`, `1.2 mg/dL`)

* **Directed Relationships (Edges):**
  * `(Patient)-[:HAS_CONDITION {diagnosis_date, status}]->(Condition)`
  * `(Patient)-[:TAKES {dosage, frequency, start_date}]->(Medication)`
  * `(Patient)-[:PRESENTS_WITH {onset_date, severity}]->(Symptom)`
  * `(Patient)-[:HAS_OBSERVATION {test_date, flag}]->(Observation)`
  * `(Medication)-[:TREATS {efficacy_rating, evidence_level}]->(Condition)`
  * `(Medication)-[:CONTRAINDICATES {severity, mechanism}]->(Condition)`
  * `(Medication)-[:INTERACTS_WITH {risk_level, description}]->(Medication)`

### 2. Medical Ontology Metadata (The Baseline)
Defined in [`clinical_graphrag/ontology/ontologies.py`](file:///d:/GraphRAG/clinical_graphrag/ontology/ontologies.py) & [`clinical_graphrag/ontology/entity_linker.py`](file:///d:/GraphRAG/clinical_graphrag/ontology/entity_linker.py):
* **Diseases & Symptoms:** SNOMED CT and ICD-10
* **Drugs & Medications:** RxNorm and FDA NDC
* **Lab Results & Observations:** LOINC
* **Confidence Gate:** Enforces threshold **> 0.85** before committing any extracted entity to the Knowledge Graph to prevent graph hallucination.

### 3. Vector Database & Embedding Metadata
Defined in [`clinical_graphrag/vector/`](file:///d:/GraphRAG/clinical_graphrag/vector/):
* **Chunking Strategy:** Semantic and recursive splitting across clinical section delimiters.
* **Chunk Size:** 512 to 1024 tokens.
* **Overlap:** 100 tokens.
* **Vector Metadata (Stored with each chunk):**
  * `patient_id` (enforces strict data isolation for K-NN search)
  * `document_type` (`progress_note`, `lab_report`, `discharge_summary`, `radiology_report`)
  * `timestamp` (prioritizes recent clinical history)

### 4. Data Processing Pipeline Metadata (PySpark & NLP)
Defined in [`clinical_graphrag/etl/`](file:///d:/GraphRAG/clinical_graphrag/etl/):
* **NER Engine:** Extracts `PROBLEM`, `TREATMENT`, `TEST`, `DRUG`, `DOSAGE`.
* **PySpark Blueprint:** Distributed ETL job specification ([`spark_pipeline.py`](file:///d:/GraphRAG/clinical_graphrag/etl/spark_pipeline.py)) using Spark NLP for Healthcare.
* **Ingestion Pipeline:** Converts raw text notes into vector chunks and verified graph nodes/relationships with confidence score > 0.85.

### 5. Multi-Agent Workflow Metadata (LangGraph)
Defined in [`clinical_graphrag/agent/workflow.py`](file:///d:/GraphRAG/clinical_graphrag/agent/workflow.py):
* **State Definition:**
  ```python
  class ClinicalAgentState(TypedDict):
      query: str
      patient_id: str
      extracted_entities: List[str]
      vector_context: List[str]      # Retrieved unstructured chunks
      graph_context: List[str]       # Retrieved Cypher paths
      contraindications_flagged: bool 
      draft_response: str
      final_response: str
  ```
* **Tooling & Safety Guardrails:**
  1. **NER Tool:** Extracts medical entities from prompt.
  2. **Semantic Search Tool:** Scoped K-NN search with `patient_id == target_patient`.
  3. **Cypher Generation Tool:** Schema-constrained, mandatory `NOT EXISTS { (m)-[:CONTRAINDICATES]->(c) }` when searching for treatments.
  4. **Clinical Synthesis Tool:** Strictly cites exact graph paths (e.g. `(Medication:Warfarin)-[:CONTRAINDICATES {severity: 'absolute', mechanism: '...'}]->(Condition:Peptic Ulcer Disease)`), asserting **UNSAFE** if contraindications exist.

---

## 🚀 Quick Start & Usage

### 1. Run the CLI Demonstration
Execute the automated two-scenario evaluation on Patient `P-98765`:
```bash
python run_demo.py
```

### 2. Launch the Streamlit Interactive Dashboard
Explore the patient's knowledge graph subgraph, run live decision queries, ingest notes, and test ontology linking:
```bash
python run_demo.py --ui
# Or directly:
streamlit run clinical_graphrag/ui/app.py
```

### 3. Launch the FastAPI REST Service
```bash
python run_demo.py --api
# Or via uvicorn:
uvicorn clinical_graphrag.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger docs available at: `http://localhost:8000/docs`

### 4. Run the Real-Time PySpark & GraphDB Streaming Demo
Simulate continuous streaming ingestion of EHR notes into the GraphDB with micro-batch processing and checkpointing:
```bash
python run_demo.py --stream
```

### 5. Run the Full Test Suite
```bash
python -m pytest tests -v
```
All 20 comprehensive tests cover schema verification, PySpark streaming ingestion, ontology thresholding (>0.85), patient vector scoping, Cypher contraindication exclusion, and end-to-end multi-agent LangGraph workflow.

---

## ⚡ Real-Time PySpark & GraphDB Streaming Ingestion

Defined in [`clinical_graphrag/etl/streaming.py`](file:///d:/GraphRAG/clinical_graphrag/etl/streaming.py):
* **Streaming Architecture:** Supports **PySpark Structured Streaming** (`spark.readStream` from Kafka topics or FileStream directories) with `writeStream.foreachBatch` micro-batch sinks.
* **Stream-to-Graph Lifecycle:**
  $$\text{Continuous Note Stream} \xrightarrow{\text{Micro-Batch}} \text{Clinical NER} \xrightarrow{\text{Confidence } > 0.85} \text{Neo4j GraphDB Commit} + \text{Vector Index} + \text{Checkpointing}$$
* **Interactive Monitoring:** Real-time streaming metrics (events ingested/sec, active patient nodes created, edges linked, rejected entities) accessible via:
  * **CLI:** `python run_demo.py --stream`
  * **Streamlit UI:** Dedicated `⚡ PySpark & GraphDB Streaming` tab with live producer and event simulator.
  * **FastAPI:** Streaming endpoints (`/api/streaming/push`, `/api/streaming/status`, `/api/streaming/start`, `/api/streaming/stop`).

---

## 🧪 Demonstration Case Study (Patient P-98765)

| Parameter | Value |
|---|---|
| **Patient ID** | `P-98765` (45 M, O+) |
| **Active Conditions** | Atrial Fibrillation (`C-102`, `I48.91`), Peptic Ulcer Disease (`C-105`, `K27.9`) |
| **Current Medication** | Lisinopril 10mg daily (`D-404`, `29046`, ACE Inhibitor) |
| **Inquiry** | *"Can we prescribe Warfarin to treat patient P-98765 for Atrial Fibrillation?"* |
| **Graph Traversal** | Detects `(Medication:Warfarin)-[:CONTRAINDICATES {severity: 'absolute'}]->(Condition:Peptic Ulcer Disease)` |
| **Safety Verdict** | **UNSAFE / CONTRAINDICATED** |
| **Safe Alternatives** | Evaluates candidate treatments satisfying `NOT EXISTS { (m)-[:CONTRAINDICATES]->(c) }`: Proposes `Metoprolol` and `Apixaban`. |
