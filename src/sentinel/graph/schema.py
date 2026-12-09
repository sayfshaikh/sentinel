"""The graph schema: five labels, eight relationship types, and their keys.

Constraints are created before the first write. Neo4j's ``MERGE`` is only
atomic against a uniqueness constraint; without one, two concurrent loaders
can create duplicate nodes and a later ``MERGE`` silently attaches to one of
them.

Labels, relationship types, and property names here are module constants,
never user input: Cypher cannot parameterise any of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neo4j import Driver

NODE_LABELS: tuple[str, ...] = (
    "Company",
    "Person",
    "Filing",
    "RiskFactor",
    "Sector",
)

RELATIONSHIP_TYPES: tuple[str, ...] = (
    "SUPPLIES",
    "COMPETES_WITH",
    "EXEC_OF",
    "MENTIONS",
    "SUBSIDIARY_OF",
    "OPERATES_IN",
    "FILED",
    "DISCLOSES",
)


@dataclass(frozen=True, slots=True)
class SchemaItem:
    """A named constraint or index, used to build its Cypher statement."""

    name: str
    label: str
    property: str
    description: str


CONSTRAINTS: tuple[SchemaItem, ...] = (
    SchemaItem(
        "company_cik",
        "Company",
        "cik",
        "SEC Central Index Key, zero-padded to 10 digits",
    ),
    SchemaItem(
        "person_id",
        "Person",
        "person_id",
        "Stable slug; display names are not unique",
    ),
    SchemaItem("filing_accession", "Filing", "accession", "SEC accession number"),
    SchemaItem(
        "risk_factor_key",
        "RiskFactor",
        "key",
        "Canonical risk slug, not the full paragraph",
    ),
    SchemaItem("sector_name", "Sector", "name", "Canonical sector label"),
)

INDEXES: tuple[SchemaItem, ...] = (
    SchemaItem(
        "company_ticker",
        "Company",
        "ticker",
        "Lookup by ticker; CIK remains the key",
    ),
    SchemaItem(
        "person_name",
        "Person",
        "name",
        "Display-name search; deliberately not unique",
    ),
    SchemaItem(
        "risk_factor_name",
        "RiskFactor",
        "name",
        "Display-name search; deliberately not unique",
    ),
)


def constraint_statements() -> list[str]:
    """Cypher for each uniqueness constraint. Idempotent, so safe on every boot."""
    return [
        f"CREATE CONSTRAINT {item.name} IF NOT EXISTS "
        f"FOR (node:{item.label}) REQUIRE node.{item.property} IS UNIQUE"
        for item in CONSTRAINTS
    ]


def index_statements() -> list[str]:
    """Cypher for each non-unique index. Also idempotent."""
    return [
        f"CREATE INDEX {item.name} IF NOT EXISTS FOR (node:{item.label}) ON (node.{item.property})"
        for item in INDEXES
    ]


def create_schema(driver: Driver, database: str | None = None) -> None:
    """Create constraints and indexes, consuming each result so errors surface now."""
    with driver.session(database=database) as session:
        for statement in (*constraint_statements(), *index_statements()):
            session.run(statement).consume()
