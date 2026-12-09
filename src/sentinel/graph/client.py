"""Lifecycle wrapper around the official Neo4j driver.

The driver is a connection pool: create one per process and share it.
Sessions are short-lived and not thread-safe, so each unit of work opens its
own. ``execute_read`` / ``execute_write`` add the driver's retry for
transient failures such as a leader election.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from neo4j import GraphDatabase

if TYPE_CHECKING:
    from neo4j import Driver, ManagedTransaction, Session


class GraphStore:
    """The adapter between Sentinel and Neo4j; the core never imports the driver."""

    def __init__(self, driver: Driver, database: str = "neo4j") -> None:
        self.driver = driver
        self.database = database

    @classmethod
    def connect(
        cls,
        uri: str,
        user: str,
        password: str,
        database: str = "neo4j",
    ) -> GraphStore:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        driver.verify_connectivity()
        return cls(driver, database)

    @contextmanager
    def session(self) -> Iterator[Session]:
        with self.driver.session(database=self.database) as session:
            yield session

    def read(self, query: str, **params: Any) -> list[dict[str, Any]]:
        def work(tx: ManagedTransaction) -> list[dict[str, Any]]:
            return [record.data() for record in tx.run(query, params)]

        with self.session() as session:
            return session.execute_read(work)

    def write(self, query: str, **params: Any) -> None:
        def work(tx: ManagedTransaction) -> None:
            tx.run(query, params).consume()

        with self.session() as session:
            session.execute_write(work)

    def close(self) -> None:
        self.driver.close()

    def __enter__(self) -> GraphStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
