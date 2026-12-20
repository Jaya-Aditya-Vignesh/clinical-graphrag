"""
Neo4j Driver Client for Clinical GraphRAG.
Handles connection pooling, session lifecycle, schema constraints, and Cypher execution.
"""

import logging
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase, Driver, Session
from clinical_graphrag.config import settings
from clinical_graphrag.schemas.graph_schema import NEO4J_DDL_CONSTRAINTS

logger = logging.getLogger(__name__)


class Neo4jClient:
    def __init__(
        self,
        uri: str = settings.NEO4J_URI,
        username: str = settings.NEO4J_USERNAME,
        password: str = settings.NEO4J_PASSWORD,
        database: str = settings.NEO4J_DATABASE
    ):
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database
        self._driver: Optional[Driver] = None
        self._is_connected: bool = False

    def connect(self) -> bool:
        """Establishes connection to Neo4j instance if reachable."""
        try:
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self.username, self.password),
                max_connection_lifetime=3600,
                max_connection_pool_size=50
            )
            # Verify connectivity
            self._driver.verify_connectivity()
            self._is_connected = True
            logger.info("Successfully connected to Neo4j at %s", self.uri)
            self.init_schema()
            return True
        except Exception as e:
            logger.warning("Neo4j connection to %s failed: %s", self.uri, e)
            self._is_connected = False
            return False

    @property
    def is_connected(self) -> bool:
        if not self._is_connected or self._driver is None:
            return False
        try:
            self._driver.verify_connectivity()
            return True
        except Exception:
            self._is_connected = False
            return False

    def init_schema(self) -> None:
        """Applies unique constraints and indexes to enforce schema integrity."""
        if not self._is_connected:
            return
        with self.get_session() as session:
            for ddl in NEO4J_DDL_CONSTRAINTS:
                try:
                    session.run(ddl)
                except Exception as ex:
                    logger.debug("Schema DDL statement warning: %s (%s)", ddl, ex)

    def get_session(self) -> Session:
        if not self._driver:
            raise ConnectionError("Neo4j driver is not initialized.")
        return self._driver.session(database=self.database)

    def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Executes a Cypher query and returns the record results as a list of dicts."""
        if not self.is_connected:
            raise ConnectionError("Neo4j server is unreachable.")
        parameters = parameters or {}
        with self.get_session() as session:
            result = session.run(query, parameters)
            return [record.data() for record in result]

    def close(self) -> None:
        if self._driver:
            self._driver.close()
            self._is_connected = False
