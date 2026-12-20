"""
Test PySpark & GraphDB Streaming Ingestion.
Verifies real-time micro-batch processing, checkpointing, and graph commits.
"""

import pytest
import shutil
from pathlib import Path
from clinical_graphrag.etl.streaming import (
    ClinicalStreamingEngine,
    ClinicalStreamEvent,
    PYSPARK_STRUCTURED_STREAMING_SCRIPT,
)


@pytest.fixture
def temp_streaming_engine(tmp_path):
    incoming = tmp_path / "incoming"
    checkpoint = tmp_path / "checkpoint"
    engine = ClinicalStreamingEngine(
        incoming_dir=str(incoming),
        checkpoint_dir=str(checkpoint),
        batch_interval_seconds=0.1
    )
    yield engine
    # Cleanup
    shutil.rmtree(tmp_path, ignore_errors=True)


def test_streaming_event_push_and_process(temp_streaming_engine):
    engine = temp_streaming_engine

    event = ClinicalStreamEvent(
        patient_id="P-STREAM-TEST",
        document_type="progress_note",
        text="Clinical stream event: Patient P-STREAM-TEST diagnosed with Essential Hypertension. Prescribed Lisinopril 10mg daily."
    )

    fpath = engine.push_event(event)
    assert Path(fpath).exists()

    # Process micro-batch
    results = engine.process_micro_batch_files()
    assert len(results) == 1
    res = results[0]

    assert res.patient_id == "P-STREAM-TEST"
    assert res.chunks_created >= 1
    # Check that Condition and Medication were committed
    committed_names = [n["name"] for n in res.committed_nodes]
    assert "Essential Hypertension" in committed_names
    assert "Lisinopril" in committed_names

    # Check metrics
    metrics = engine.get_metrics()
    assert metrics.total_events_ingested == 1
    assert metrics.processed_batches == 1
    assert metrics.graph_nodes_committed >= 2


def test_pyspark_script_blueprint_availability():
    assert "spark.readStream" in PYSPARK_STRUCTURED_STREAMING_SCRIPT
    assert "foreachBatch" in PYSPARK_STRUCTURED_STREAMING_SCRIPT
    assert "checkpointLocation" in PYSPARK_STRUCTURED_STREAMING_SCRIPT
    assert "neo4j" in PYSPARK_STRUCTURED_STREAMING_SCRIPT
