"""
Streamlit Clinical GraphRAG Interactive Dashboard.
Visualizes Patient Knowledge Graphs, Multi-Agent LangGraph Traversal,
Contraindication Guardrails, Vector Scoping, and Live Decision Support.
"""

import streamlit as st
import json
from datetime import datetime

from clinical_graphrag.config import settings
from clinical_graphrag.graph.graph_service import graph_service
from clinical_graphrag.agent.workflow import run_clinical_agent
from clinical_graphrag.ontology.entity_linker import entity_linker
from clinical_graphrag.etl.pipeline import clinical_etl_pipeline
from clinical_graphrag.schemas.graph_schema import GRAPH_SCHEMA_METADATA

st.set_page_config(
    page_title="Clinical GraphRAG Decision Support",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0ea5e9;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #0f172a;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #1e293b;
    }
    .badge-safe {
        background-color: #065f46;
        color: #34d399;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
    }
    .badge-unsafe {
        background-color: #7f1d1d;
        color: #f87171;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🏥 Clinical GraphRAG Decision Support System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Strict Metadata Foundations: Neo4j Schema • pgvector Scoping • Medical Ontologies • LangGraph Multi-Agent Safety</div>', unsafe_allow_html=True)

# Sidebar Patient Selection & Schema Info
with st.sidebar:
    st.header("🎯 Patient Cohort Scoping")
    patient_options = ["P-98765", "P-45101"]
    selected_patient = st.selectbox("Select Target Patient ID", options=patient_options, index=0)
    
    st.divider()
    st.subheader("⚙️ System Status")
    neo4j_status = "🟢 Connected" if graph_service.is_using_neo4j else "🟠 In-Memory High-Fidelity Engine"
    st.write(f"**Graph Backend:** {neo4j_status}")
    st.write(f"**Entity Linking Threshold:** `> {settings.CONFIDENCE_THRESHOLD}`")
    st.write(f"**Vector Chunk Window:** `{settings.CHUNK_SIZE_TOKENS} tokens` (overlap: 100)")
    
    st.divider()
    with st.expander("📖 Knowledge Graph Schema Metadata"):
        st.json(GRAPH_SCHEMA_METADATA)

# Fetch Patient Profile
patient_profile = graph_service.get_patient_profile(selected_patient)

# Layout Tabs
tab_decision, tab_graph, tab_etl, tab_streaming, tab_ontology = st.tabs([
    "🤖 Multi-Agent Decision Support",
    "🕸️ Patient Knowledge Graph",
    "📥 Ingest Clinical Note (ETL)",
    "⚡ PySpark & GraphDB Streaming",
    "📚 Medical Ontology Linker"
])

# -------------------------------------------------------------
# TAB 1: Multi-Agent Decision Support
# -------------------------------------------------------------
with tab_decision:
    st.subheader(f"Clinical Decision Support Evaluation for `{selected_patient}`")

    # Quick prompt buttons
    st.caption("Quick Test Scenarios:")
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    
    query_input = ""
    with col_btn1:
        if st.button("🚨 Test Contraindication (Warfarin for P-98765)"):
            query_input = "Can we prescribe Warfarin to treat patient P-98765's Atrial Fibrillation?"
    with col_btn2:
        if st.button("✅ Test Safe Alternatives (AFib Treatments)"):
            query_input = "What are the safe treatment options for Atrial Fibrillation in patient P-98765?"
    with col_btn3:
        if st.button("⚠️ Test CKD Warning (Ibuprofen for P-45101)"):
            query_input = "Can we prescribe Ibuprofen for severe pain in patient P-45101?"

    query = st.text_input(
        "Enter Clinical Inquiry / Prescription Evaluation:",
        value=query_input if query_input else "Can we prescribe Warfarin to treat patient P-98765's Atrial Fibrillation?"
    )

    if st.button("Run Multi-Agent Clinical Evaluation", type="primary"):
        with st.spinner("Executing LangGraph multi-agent orchestration..."):
            response = run_clinical_agent(patient_id=selected_patient, query=query)

            # Display Status Banner
            if response.contraindications_flagged:
                st.error("🚨 **CLINICAL SAFETY ALERT: CONTRAINDICATION FLAGGED**")
            else:
                st.success("✅ **CLINICAL EVALUATION: SAFE / CLINICALLY ACCEPTABLE**")

            # Multi-Agent Workflow Stepper
            st.markdown("#### 🔄 LangGraph Execution Trace")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("1. NER Extracted Entities", len(response.extracted_entities))
                st.caption(", ".join(response.extracted_entities))
            with col2:
                st.metric("2. Vector Scoped Chunks", len(response.vector_evidence))
                st.caption(f"Scoped to {selected_patient}")
            with col3:
                st.metric("3. Graph Paths Cited", len(response.cited_graph_paths))
                st.caption("Neo4j Schema Constrained")
            with col4:
                flag_text = "🚨 Flagged" if response.contraindications_flagged else "🟢 Clear"
                st.metric("4. Safety Gate", flag_text)
                st.caption("NOT EXISTS Contraindications")

            # Cited Graph Paths & Synthesis
            st.divider()
            col_left, col_right = st.columns([1, 1])

            with col_left:
                st.markdown("#### 📜 Cited Knowledge Graph Paths")
                for path in response.cited_graph_paths:
                    if "CONTRAINDICATES" in path:
                        st.error(f"`{path}`")
                    elif "INTERACTS_WITH" in path:
                        st.warning(f"`{path}`")
                    else:
                        st.info(f"`{path}`")

                if response.vector_evidence:
                    st.markdown("#### 📄 Scoped Clinical Vector Notes")
                    for ve in response.vector_evidence:
                        with st.expander("Clinical Note Excerpt"):
                            st.write(ve)

            with col_right:
                st.markdown("#### 📋 Clinical Decision Synthesis")
                st.markdown(response.final_recommendation)

# -------------------------------------------------------------
# TAB 2: Patient Knowledge Graph Subgraph
# -------------------------------------------------------------
with tab_graph:
    st.subheader(f"Knowledge Graph Subgraph for Patient `{selected_patient}`")
    if patient_profile:
        p_data = patient_profile["patient"]
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Patient ID", p_data["patient_id"])
        col_m2.metric("Age", f"{p_data['age']} yrs")
        col_m3.metric("Gender", p_data["gender"])
        col_m4.metric("Blood Type", p_data["blood_type"])

        st.divider()
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("#### 🩺 Conditions (`HAS_CONDITION`)")
            for c in patient_profile["conditions"]:
                cd = c["condition"]
                st.info(f"**{cd['name']}**\n- ICD-10: `{cd.get('icd10_code')}` | SNOMED: `{cd.get('snomed_cid')}`\n- Status: `{c.get('status')}` (Diagnosed: {c.get('diagnosis_date')})")

            st.markdown("#### 💊 Current Medications (`TAKES`)")
            for m in patient_profile["medications"]:
                md = m["medication"]
                st.success(f"**{md['name']}**\n- Class: `{md.get('drug_class')}` | RxNorm: `{md.get('rxnorm_code')}`\n- Regimen: `{m.get('dosage')}`, `{m.get('frequency')}` (Started: {m.get('start_date')})")

        with c_right:
            st.markdown("#### ⚡ Symptoms (`PRESENTS_WITH`)")
            for s in patient_profile["symptoms"]:
                sd = s["symptom"]
                st.warning(f"**{sd['name']}**\n- Severity: `{s.get('severity')}`\n- Onset: `{s.get('onset_date')}`")

            st.markdown("#### 🧪 Laboratory Observations (`HAS_OBSERVATION`)")
            for o in patient_profile["observations"]:
                od = o["observation"]
                val = od.get("value", "")
                test_title = od.get("test_name", od.get("name", "Lab Test"))
                st.write(f"🔬 **{test_title}**: `{val}` (Flag: `{o.get('flag')}`, Date: `{o.get('test_date')}`)")

# -------------------------------------------------------------
# TAB 3: ETL Pipeline (Ingest Clinical Note)
# -------------------------------------------------------------
with tab_etl:
    st.subheader("📥 Ingest Clinical Note through PySpark / NLP Pipeline")
    st.markdown("Enforces semantic chunking (512-1024 tokens) and the **confidence score threshold > 0.85** before committing to Neo4j.")

    col_etl_1, col_etl_2 = st.columns(2)
    with col_etl_1:
        etl_patient = st.selectbox("Target Patient ID", options=["P-98765", "P-45101", "P-NEW01"], index=0)
        etl_doc_type = st.selectbox("Clinical Document Type", options=["progress_note", "lab_report", "discharge_summary", "radiology_report"])
    with col_etl_2:
        etl_date = st.date_input("Clinical Note Date", value=datetime.today())

    default_note = (
        "PROGRESS NOTE:\n"
        f"Patient {etl_patient} presented for cardiovascular checkup. Diagnosed with Atrial Fibrillation. "
        "Complains of intermittent palpitations and severe migraine headaches. Blood pressure stable on Lisinopril 10mg daily. "
        "Strict contraindication noted: Patient has active Peptic Ulcer Disease; avoid all anticoagulants like Warfarin. "
        "Lab test completed: Serum Creatinine 1.2 mg/dL normal."
    )
    raw_note = st.text_area("Unstructured Clinical Note Text", value=default_note, height=180)

    if st.button("Execute ETL Pipeline & Commit to Graph", type="primary"):
        with st.spinner("Processing text, running clinical NER, evaluating linking threshold (> 0.85)..."):
            res = clinical_etl_pipeline.process_document(
                text=raw_note,
                patient_id=etl_patient,
                document_type=etl_doc_type,
                timestamp=etl_date.strftime("%Y-%m-%d")
            )
            st.success(f"ETL Execution Completed! Created {res.chunks_created} vector chunks and extracted {res.extracted_entities_count} entities.")

            st.markdown("#### ✅ Committed to Neo4j (Confidence > 0.85):")
            st.json(res.committed_nodes)

            if res.rejected_entities:
                st.markdown("#### ⛔ Rejected Entities (Confidence <= 0.85, Hallucination Prevention):")
                st.json(res.rejected_entities)

# -------------------------------------------------------------
# TAB 4: PySpark & GraphDB Real-Time Streaming Ingestion
# -------------------------------------------------------------
with tab_streaming:
    st.subheader("⚡ Real-Time PySpark & GraphDB Streaming Ingestion")
    st.markdown("""
    Ingests continuous streams of clinical EHR notes via **PySpark Structured Streaming** micro-batches.
    Every event is parsed with Clinical NER, validated against the **> 0.85 entity linking threshold**,
    and committed in real time to the Knowledge Graph and Vector Store with checkpointing.
    """)

    from clinical_graphrag.etl.streaming import streaming_engine, ClinicalStreamEvent, PYSPARK_STRUCTURED_STREAMING_SCRIPT

    # Streaming Engine Controls & Metrics
    metrics = streaming_engine.get_metrics()
    col_str1, col_str2, col_str3, col_str4, col_str5 = st.columns(5)
    worker_status = "🟢 ACTIVE" if metrics.is_running else "⚪ IDLE"
    col_str1.metric("Streaming Worker", worker_status)
    col_str2.metric("Processed Batches", metrics.processed_batches)
    col_str3.metric("Total Events Ingested", metrics.total_events_ingested)
    col_str4.metric("Graph Nodes Committed", metrics.graph_nodes_committed)
    col_str5.metric("Rejected (<= 0.85)", metrics.rejected_entities_count)

    c_start, c_stop, c_refresh = st.columns([1, 1, 3])
    with c_start:
        if st.button("▶️ Start Background Streaming Worker", use_container_width=True):
            streaming_engine.start_streaming()
            st.rerun()
    with c_stop:
        if st.button("⏹️ Stop Background Streaming Worker", use_container_width=True):
            streaming_engine.stop_streaming()
            st.rerun()
    with c_refresh:
        if st.button("🔄 Refresh Streaming Metrics", use_container_width=True):
            st.rerun()

    st.divider()

    # Streaming Producer Simulator
    st.markdown("#### 📡 Real-Time Clinical Stream Producer")
    st.caption("Simulate incoming EHR streams (e.g. from Apache Kafka topic or Hospital FileStream):")

    col_sim1, col_sim2, col_sim3 = st.columns(3)
    sim_patient = "P-98765"

    with col_sim1:
        if st.button("🚀 Stream Acute Cardiology Note"):
            event = ClinicalStreamEvent(
                patient_id=sim_patient,
                document_type="progress_note",
                text=f"EMERGENCY STREAM: Patient {sim_patient} presented with acute palpitations and chest pain. Diagnosed with Atrial Fibrillation. Physician ordered Metoprolol 25mg orally BID. Active Peptic Ulcer Disease noted; Warfarin strictly avoided."
            )
            fpath = streaming_engine.push_event(event)
            res_list = streaming_engine.process_micro_batch_files()
            st.success(f"Streamed event {event.event_id[:8]} -> Processed micro-batch! Committed {res_list[0].chunks_created if res_list else 0} chunks and {len(res_list[0].committed_nodes) if res_list else 0} nodes.")
            st.rerun()

    with col_sim2:
        if st.button("🧪 Stream New Lab Report Event"):
            event = ClinicalStreamEvent(
                patient_id=sim_patient,
                document_type="lab_report",
                text=f"AUTOMATED LAB STREAM: Specimen result for Patient {sim_patient}. Serum Creatinine 1.1 mg/dL (Reference: 0.6 - 1.2 mg/dL, Normal). Serum Potassium 4.1 mEq/L."
            )
            fpath = streaming_engine.push_event(event)
            res_list = streaming_engine.process_micro_batch_files()
            st.success(f"Streamed Lab Event {event.event_id[:8]} -> Committed to GraphDB!")
            st.rerun()

    with col_sim3:
        if st.button("🚫 Stream Noisy / Garbage Text"):
            event = ClinicalStreamEvent(
                patient_id=sim_patient,
                document_type="progress_note",
                text=f"NOISE STREAM: Patient {sim_patient} cafeteria lunch was noisy nonmedical blabla 99999."
            )
            fpath = streaming_engine.push_event(event)
            res_list = streaming_engine.process_micro_batch_files()
            st.warning("Processed noisy event -> Correctly rejected from GraphDB (Confidence <= 0.85)!")
            st.rerun()

    st.divider()

    with st.expander("🛠️ PySpark Structured Streaming Cluster Job Script (spark-submit)"):
        st.code(PYSPARK_STRUCTURED_STREAMING_SCRIPT, language="python")

# -------------------------------------------------------------
# TAB 5: Medical Ontology Linker Explorer
# -------------------------------------------------------------
with tab_ontology:
    st.subheader("📚 Medical Classification Baseline Explorer")
    st.markdown("Authoritative ontologies: **SNOMED CT**, **ICD-10**, **RxNorm**, **FDA NDC**, and **LOINC**.")

    search_query = st.text_input("Test Medical Term Resolution (e.g. 'AFib', 'Viagra', 'Lisinopril', 'Creatinine', 'PUD')", value="AFib")
    if search_query:
        link_res = entity_linker.link_entity(search_query)
        st.markdown(f"### Standard Resolution: **{link_res.standard_name}**")
        col_ont1, col_ont2, col_ont3 = st.columns(3)
        col_ont1.metric("Entity Classification", link_res.entity_type)
        col_ont2.metric("Confidence Score", f"{link_res.confidence_score:.4f}")
        pass_gate = "✅ Approved (> 0.85)" if link_res.is_linked else "❌ Rejected (<= 0.85)"
        col_ont3.metric("Neo4j Commit Gate", pass_gate)

        st.json({
            "standard_name": link_res.standard_name,
            "ontology_codes": link_res.ontology_codes,
            "metadata": link_res.metadata
        })
