"""
Configuration module for Clinical GraphRAG system.
Contains environment variables, connection parameters, thresholds, and schema definitions.
"""

from typing import List, Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # System info
    APP_NAME: str = "Clinical GraphRAG System"
    ENV: str = "development"
    DEBUG: bool = True

    # 1. Knowledge Graph (Neo4j)
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USERNAME: str = "neo4j"
    NEO4J_PASSWORD: str = "password"
    NEO4J_DATABASE: str = "neo4j"
    USE_IN_MEMORY_GRAPH_FALLBACK: bool = True  # Allows offline/local zero-dependency operation

    # 2. Vector DB & Embeddings (pgvector / Pinecone / Local)
    VECTOR_DB_BACKEND: Literal["pgvector", "pinecone", "local"] = "local"
    PGVECTOR_URL: str = "postgresql://postgres:postgres@localhost:5432/clinical_vector"
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX_NAME: str = "clinical-notes"
    
    EMBEDDING_MODEL_NAME: str = "PubMedBERT"  # Domain-specific: PubMedBERT / MedCPT / text-embedding-3-large
    EMBEDDING_DIMENSION: int = 768
    CHUNK_SIZE_TOKENS: int = 768  # Range: 512 to 1024 tokens
    CHUNK_OVERLAP_TOKENS: int = 100

    # 3. Clinical ETL & NLP
    CONFIDENCE_THRESHOLD: float = 0.85  # Entity linking threshold > 0.85 before committing to Neo4j
    EXTRACTION_ENTITIES: List[str] = ["PROBLEM", "TREATMENT", "TEST", "DRUG", "DOSAGE"]

    # 4. Multi-Agent & LLM
    LLM_PROVIDER: Literal["mock", "openai", "gemini", "groq", "ollama"] = "mock"
    LLM_MODEL: str = "gpt-4o"
    OPENAI_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    GROQ_API_KEY: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="allow")


settings = Settings()
