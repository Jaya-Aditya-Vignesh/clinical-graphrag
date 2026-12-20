"""
PySpark Structured Streaming & Real-Time GraphDB Ingestion Engine.
Processes continuous streams of clinical EHR notes, extracts clinical NER tags,
enforces the > 0.85 entity linking threshold, and commits nodes/edges to Neo4j / GraphDB.
"""

import os
import time
import json
import uuid
import logging
import threading
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from pathlib import Path
from pydantic import BaseModel, Field

from clinical_graphrag.config import settings
from clinical_graphrag.schemas.vector_schema import ClinicalDocumentType
from clinical_graphrag.etl.pipeline import clinical_etl_pipeline, ETLIngestResult

logger = logging.getLogger(__name__)


# =====================================================================
# 1. STREAMING DATA MODELS & SCHEMAS
# =====================================================================

class ClinicalStreamEvent(BaseModel):
    """Represents a streaming clinical note event ingested from Kafka or FileStream."""
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str = Field(..., description="Target patient ID")
    document_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_type: ClinicalDocumentType = Field(..., description="Category of clinical note")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    text: str = Field(..., description="Raw narrative text")


class StreamingMetrics(BaseModel):
    """Real-time monitoring metrics for GraphDB streaming ingestion."""
    is_running: bool = False
    engine_type: str = "PySpark Structured Streaming Compatible Engine"
    processed_batches: int = 0
    total_events_ingested: int = 0
    graph_nodes_committed: int = 0
    graph_edges_committed: int = 0
    rejected_entities_count: int = 0
    last_batch_timestamp: Optional[str] = None
    checkpoint_directory: str = ""
    incoming_directory: str = ""


# =====================================================================
# 2. PYSPARK STRUCTURED STREAMING CLUSTER SCRIPT BLUEPRINT
# =====================================================================

PYSPARK_STRUCTURED_STREAMING_SCRIPT = '''
"""
Production PySpark Structured Streaming Job for Neo4j / GraphDB Ingestion.
Run with spark-submit:
    spark-submit --packages org.neo4j.spark:neo4j-connector-apache-spark_2.12:5.3.0,org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 \\
                 pyspark_streaming_job.py
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, udf
from pyspark.sql.types import StructType, StructField, StringType
from clinical_graphrag.etl.pipeline import clinical_etl_pipeline

def main():
    spark = SparkSession.builder \\
        .appName("Clinical-GraphDB-Structured-Streaming") \\
        .config("neo4j.url", "bolt://localhost:7687") \\
        .config("neo4j.authentication.basic.username", "neo4j") \\
        .config("neo4j.authentication.basic.password", "password") \\
        .getOrCreate()

    # Define streaming schema for clinical events
    stream_schema = StructType([
        StructField("event_id", StringType(), False),
        StructField("patient_id", StringType(), False),
        StructField("document_id", StringType(), False),
        StructField("document_type", StringType(), False),
        StructField("timestamp", StringType(), False),
        StructField("text", StringType(), False)
    ])

    # 1. Stream Source: File Stream directory or Kafka topic
    # For FileStream:
    incoming_df = spark.readStream \\
        .schema(stream_schema) \\
        .json("data/streaming_incoming")

    # 2. Micro-batch processor into Neo4j GraphDB & Vector Store
    def process_micro_batch(batch_df, batch_id):
        print(f"--- Processing Micro-Batch ID: {batch_id} ---")
        records = batch_df.collect()
        for row in records:
            # Executes NER extraction, confidence check > 0.85, and commits to GraphDB
            result = clinical_etl_pipeline.process_document(
                text=row.text,
                patient_id=row.patient_id,
                document_type=row.document_type,
                timestamp=row.timestamp
            )
            print(f"Committed {len(result.committed_nodes)} nodes to GraphDB for patient {row.patient_id}")

    # 3. Start Streaming Sink with Checkpointing
    query = incoming_df.writeStream \\
        .foreachBatch(process_micro_batch) \\
        .option("checkpointLocation", "data/checkpoints/clinical_graph_stream") \\
        .start()

    query.awaitTermination()

if __name__ == "__main__":
    main()
'''


# =====================================================================
# 3. CONTINUOUS STREAMING INGESTION ENGINE
# =====================================================================

class ClinicalStreamingEngine:
    """
    Micro-batch streaming engine that continuously ingests streaming EHR notes
    into GraphDB and Vector Store with checkpointing and real-time metrics.
    """

    def __init__(
        self,
        incoming_dir: str = "data/streaming_incoming",
        checkpoint_dir: str = "data/checkpoints/clinical_graph_stream",
        batch_interval_seconds: float = 1.0
    ):
        self.incoming_dir = Path(incoming_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.batch_interval = batch_interval_seconds
        
        # Ensure directories exist
        self.incoming_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics = StreamingMetrics(
            checkpoint_directory=str(self.checkpoint_dir),
            incoming_directory=str(self.incoming_dir)
        )
        
        self._is_running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._processed_files = set()
        self._load_checkpoint()

    def _load_checkpoint(self):
        """Loads state from checkpoint directory if exists."""
        ckpt_file = self.checkpoint_dir / "processed_offsets.json"
        if ckpt_file.exists():
            try:
                with open(ckpt_file, "r") as f:
                    data = json.load(f)
                    self._processed_files = set(data.get("processed_files", []))
                    self.metrics.total_events_ingested = data.get("total_events", 0)
                    self.metrics.processed_batches = data.get("processed_batches", 0)
            except Exception as e:
                logger.warning("Could not read checkpoint file: %s", e)

    def _save_checkpoint(self):
        """Saves processed file offsets and metrics to checkpoint directory."""
        ckpt_file = self.checkpoint_dir / "processed_offsets.json"
        try:
            with open(ckpt_file, "w") as f:
                json.dump({
                    "processed_files": list(self._processed_files),
                    "total_events": self.metrics.total_events_ingested,
                    "processed_batches": self.metrics.processed_batches,
                    "updated_at": datetime.now(timezone.utc).isoformat()
                }, f, indent=2)
        except Exception as e:
            logger.warning("Could not write checkpoint file: %s", e)

    def push_event(self, event: ClinicalStreamEvent) -> str:
        """
        Pushes an event to the streaming input directory for real-time micro-batch pickup.
        """
        file_path = self.incoming_dir / f"event_{int(time.time()*1000)}_{event.event_id[:8]}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(event.model_dump_json(indent=2))
        return str(file_path)

    def process_micro_batch_files(self) -> List[ETLIngestResult]:
        """
        Reads pending streaming event files and processes them into GraphDB.
        """
        results: List[ETLIngestResult] = []
        files = sorted(self.incoming_dir.glob("*.json"))
        pending_files = [f for f in files if f.name not in self._processed_files]

        if not pending_files:
            return results

        with self._lock:
            for fpath in pending_files:
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        event = ClinicalStreamEvent(**data)

                    # Execute Clinical ETL pipeline: NER -> Linker (>0.85) -> GraphDB & Vector Store
                    res = clinical_etl_pipeline.process_document(
                        text=event.text,
                        patient_id=event.patient_id,
                        document_type=event.document_type,
                        timestamp=event.timestamp
                    )
                    results.append(res)

                    # Update metrics
                    self.metrics.total_events_ingested += 1
                    self.metrics.graph_nodes_committed += len(res.committed_nodes)
                    self.metrics.graph_edges_committed += len(res.committed_relationships)
                    self.metrics.rejected_entities_count += len(res.rejected_entities)

                    self._processed_files.add(fpath.name)
                except Exception as ex:
                    logger.error("Error processing streaming event file %s: %s", fpath, ex)

            self.metrics.processed_batches += 1
            self.metrics.last_batch_timestamp = datetime.now(timezone.utc).isoformat()
            self._save_checkpoint()

        return results

    def _worker_loop(self):
        """Background continuous micro-batch polling loop."""
        logger.info("Clinical GraphDB Streaming Worker started.")
        while self._is_running:
            try:
                self.process_micro_batch_files()
            except Exception as e:
                logger.error("Error in streaming worker loop: %s", e)
            time.sleep(self.batch_interval)
        logger.info("Clinical GraphDB Streaming Worker stopped.")

    def start_streaming(self):
        """Starts background streaming ingestion thread."""
        if self._is_running:
            return
        self._is_running = True
        self.metrics.is_running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()
        logger.info("Started ClinicalStreamingEngine background thread.")

    def stop_streaming(self):
        """Stops background streaming ingestion thread."""
        self._is_running = False
        self.metrics.is_running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        logger.info("Stopped ClinicalStreamingEngine background thread.")

    def get_metrics(self) -> StreamingMetrics:
        with self._lock:
            self.metrics.is_running = self._is_running
            return self.metrics.model_copy()


streaming_engine = ClinicalStreamingEngine()
