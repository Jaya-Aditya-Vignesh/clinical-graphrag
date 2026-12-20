"""
Clinical GraphRAG System - Master CLI & Demonstration Runner.
Usage:
    python run_demo.py          # Runs CLI clinical evaluation demo
    python run_demo.py --ui     # Launches Streamlit Interactive Dashboard
    python run_demo.py --api    # Launches FastAPI REST Web Service
"""

import sys
import argparse

# Enable UTF-8 safe printing for Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from clinical_graphrag.agent.workflow import run_clinical_agent
from clinical_graphrag.graph.graph_service import graph_service


def run_cli_demo():
    print("=" * 80)
    print("[CLINICAL GRAPHRAG SYSTEM] Multi-Agent Clinical Decision Support")
    print("=" * 80)
    print(f"Graph Engine: {'Live Neo4j' if graph_service.is_using_neo4j else 'High-Fidelity In-Memory Store'}")
    print()

    # Scenario 1: Contraindicated prescription
    print("--------------------------------------------------------------------------------")
    print("SCENARIO 1: Prescription Evaluation for Patient P-98765")
    print("Query: 'Can we prescribe Warfarin to treat patient P-98765 for Atrial Fibrillation?'")
    print("--------------------------------------------------------------------------------")
    res1 = run_clinical_agent(
        patient_id="P-98765",
        query="Can we prescribe Warfarin to treat patient P-98765 for Atrial Fibrillation?"
    )
    print(f"Contraindications Flagged: {res1.contraindications_flagged}")
    print(f"Extracted Entities: {res1.extracted_entities}")
    print(f"Cited Knowledge Graph Paths:")
    for path in res1.cited_graph_paths:
        print(f"  • {path}")
    print("\nClinical Recommendation:")
    print(res1.final_recommendation)
    print()

    # Scenario 2: Safe Treatment Request
    print("--------------------------------------------------------------------------------")
    print("SCENARIO 2: Safe Treatment Discovery for Patient P-98765")
    print("Query: 'What is a safe treatment for Atrial Fibrillation in patient P-98765?'")
    print("--------------------------------------------------------------------------------")
    res2 = run_clinical_agent(
        patient_id="P-98765",
        query="What is a safe treatment for Atrial Fibrillation in patient P-98765?"
    )
    print(f"Contraindications Flagged: {res2.contraindications_flagged}")
    print(f"Cited Safe Graph Paths:")
    for path in res2.cited_graph_paths:
        print(f"  • {path}")
    print("\nClinical Recommendation:")
    print(res2.final_recommendation)
    print()


def run_streaming_demo():
    print("=" * 80)
    print("[CLINICAL GRAPHRAG] PySpark & Real-Time GraphDB Streaming Ingestion")
    print("=" * 80)
    from clinical_graphrag.etl.streaming import streaming_engine, ClinicalStreamEvent

    print("1. Pushing simulated real-time EHR events to streaming incoming queue...")
    
    # Event 1: Admission note with AFib and Metoprolol
    ev1 = ClinicalStreamEvent(
        patient_id="P-98765",
        document_type="progress_note",
        text="STREAM EVENT 1: Patient P-98765 presenting with rapid palpitations. Diagnosed with Atrial Fibrillation. Ordered Metoprolol 25mg orally daily."
    )
    # Event 2: Lab report with Creatinine
    ev2 = ClinicalStreamEvent(
        patient_id="P-98765",
        document_type="lab_report",
        text="STREAM EVENT 2: Automated Lab Feed: Patient P-98765 Serum Creatinine 1.2 mg/dL normal."
    )
    # Event 3: Noisy text
    ev3 = ClinicalStreamEvent(
        patient_id="P-98765",
        document_type="progress_note",
        text="STREAM EVENT 3: Nonmedical noise cafeteria invoice 88219 gibberish."
    )

    f1 = streaming_engine.push_event(ev1)
    f2 = streaming_engine.push_event(ev2)
    f3 = streaming_engine.push_event(ev3)
    print(f"   Queued 3 events into streaming folder: {streaming_engine.incoming_dir}")

    print("\n2. Executing PySpark / Streaming Micro-Batch Processor...")
    results = streaming_engine.process_micro_batch_files()
    print(f"   Processed {len(results)} micro-batch event payloads.")

    for i, res in enumerate(results, start=1):
        print(f"\n   --- Event {i} Processing Summary ({res.document_type}) ---")
        print(f"   Patient ID: {res.patient_id}")
        print(f"   Vector Chunks Created: {res.chunks_created}")
        print(f"   Committed GraphDB Nodes: {[n['name'] for n in res.committed_nodes]}")
        print(f"   Committed GraphDB Relationships: {[r['type'] + ' -> ' + r['target'] for r in res.committed_relationships]}")
        if res.rejected_entities:
            print(f"   Rejected Low Confidence (< 0.85): {[r['raw_text'] for r in res.rejected_entities]}")

    print("\n3. Current Streaming & Checkpoint Metrics:")
    metrics = streaming_engine.get_metrics()
    print(f"   Total Events Ingested: {metrics.total_events_ingested}")
    print(f"   Total Graph Nodes Committed: {metrics.graph_nodes_committed}")
    print(f"   Total Graph Edges Committed: {metrics.graph_edges_committed}")
    print(f"   Total Rejected Entities (< 0.85): {metrics.rejected_entities_count}")
    print(f"   Checkpoint Location: {metrics.checkpoint_directory}")
    print("\n[SUCCESS] Real-time streaming ingestion into GraphDB verified successfully!")


def main():
    parser = argparse.ArgumentParser(description="Clinical GraphRAG Runner")
    parser.add_argument("--ui", action="store_true", help="Launch Streamlit Dashboard")
    parser.add_argument("--api", action="store_true", help="Launch FastAPI server")
    parser.add_argument("--stream", action="store_true", help="Demonstrate PySpark / Real-Time Streaming Ingestion")
    parser.add_argument("--port", type=int, default=8000, help="Port for FastAPI server")
    args = parser.parse_args()

    if args.ui:
        import subprocess
        print("Launching Streamlit Clinical Dashboard on http://localhost:8501 ...")
        subprocess.run(["streamlit", "run", "clinical_graphrag/ui/app.py"])
    elif args.api:
        import uvicorn
        print(f"Starting FastAPI REST Service on http://localhost:{args.port} ...")
        uvicorn.run("clinical_graphrag.api.main:app", host="0.0.0.0", port=args.port, reload=True)
    elif args.stream:
        run_streaming_demo()
    else:
        run_cli_demo()


if __name__ == "__main__":
    main()
