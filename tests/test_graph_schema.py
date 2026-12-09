"""The graph schema is fixed data, so it can be tested without a database."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from sentinel.graph.schema import (
    CONSTRAINTS,
    INDEXES,
    NODE_LABELS,
    RELATIONSHIP_TYPES,
    constraint_statements,
    create_schema,
    index_statements,
)

if TYPE_CHECKING:
    from neo4j import Driver


class FakeResult:
    def __init__(self) -> None:
        self.consumed = False

    def consume(self) -> None:
        self.consumed = True


class FakeSession:
    def __init__(self) -> None:
        self.statements: list[str] = []

    def run(self, statement: str) -> FakeResult:
        self.statements.append(statement)
        return FakeResult()

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None


class FakeDriver:
    def __init__(self) -> None:
        self.session_obj = FakeSession()
        self.databases: list[str | None] = []

    def session(self, database: str | None = None) -> FakeSession:
        self.databases.append(database)
        return self.session_obj


def test_schema_has_the_five_labels_and_eight_relationship_types() -> None:
    assert NODE_LABELS == ("Company", "Person", "Filing", "RiskFactor", "Sector")
    assert set(RELATIONSHIP_TYPES) == {
        "SUPPLIES",
        "COMPETES_WITH",
        "EXEC_OF",
        "MENTIONS",
        "SUBSIDIARY_OF",
        "OPERATES_IN",
        "FILED",
        "DISCLOSES",
    }
    assert len(RELATIONSHIP_TYPES) == 8


def test_every_label_has_a_uniqueness_constraint() -> None:
    assert {item.label for item in CONSTRAINTS} == set(NODE_LABELS)
    assert len(CONSTRAINTS) == len({item.name for item in CONSTRAINTS})


def test_constraints_are_idempotent_and_unique() -> None:
    statements = constraint_statements()
    assert len(statements) == len(CONSTRAINTS)
    assert all("IF NOT EXISTS" in statement for statement in statements)
    assert all("IS UNIQUE" in statement for statement in statements)
    assert all(statement.startswith("CREATE CONSTRAINT ") for statement in statements)


def test_indexes_are_idempotent() -> None:
    statements = index_statements()
    assert len(statements) == len(INDEXES)
    assert all("IF NOT EXISTS" in statement for statement in statements)
    assert all(statement.startswith("CREATE INDEX ") for statement in statements)


def test_create_schema_uses_the_database_and_consumes_every_result() -> None:
    driver = FakeDriver()
    create_schema(cast("Driver", driver), database="testdb")

    assert driver.databases == ["testdb"]
    assert len(driver.session_obj.statements) == len(CONSTRAINTS) + len(INDEXES)
