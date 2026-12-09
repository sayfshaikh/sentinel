"""Create the graph schema, load a synthetic fixture, and run all ten queries.

    docker compose up -d neo4j
    uv run python scripts/graph_smoke.py

The fixture is synthetic: invented companies and relationships, not market
data. It exists so every query has a known non-empty answer. Will replaces
it with entities extracted from filings.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import TYPE_CHECKING

from tabulate import tabulate

from sentinel.config import get_settings, graph_store_from_config
from sentinel.graph.queries import QUERIES, Query
from sentinel.graph.schema import RELATIONSHIP_TYPES, create_schema

if TYPE_CHECKING:
    from neo4j import Session

    from sentinel.graph.client import GraphStore

COMPANIES = [
    {"cik": "0000000001", "ticker": "ACM", "name": "Acme Semiconductor"},
    {"cik": "0000000002", "ticker": "BOR", "name": "Borealis Systems"},
    {"cik": "0000000003", "ticker": "CYG", "name": "Cygnus Fabrication"},
    {"cik": "0000000004", "ticker": "DEL", "name": "Delta Components"},
    {"cik": "0000000005", "ticker": "ECH", "name": "Echo Software"},
    {"cik": "0000000006", "ticker": "FOX", "name": "Foxtrot Cloud"},
    {"cik": "0000000007", "ticker": "GAM", "name": "Gamma Capital"},
    {"cik": "0000000008", "ticker": "HEL", "name": "Helix Energy"},
    {"cik": "0000000009", "ticker": "ION", "name": "Ion Networks"},
    {"cik": "0000000010", "ticker": "JAD", "name": "Jade Devices"},
    {"cik": "0000000011", "ticker": "KAI", "name": "Kai Materials"},
    {"cik": "0000000012", "ticker": "ACML", "name": "Acme Labs"},
    {"cik": "0000000013", "ticker": "BORR", "name": "Borealis Retail"},
    {"cik": "0000000014", "ticker": "CYGF", "name": "Cygnus Foundry"},
]

SECTORS = ["Semiconductors", "Consumer Hardware", "Software", "Banking", "Energy"]

OPERATES_IN = [
    ("ACM", "Semiconductors"),
    ("CYG", "Semiconductors"),
    ("ION", "Semiconductors"),
    ("KAI", "Semiconductors"),
    ("BOR", "Consumer Hardware"),
    ("DEL", "Consumer Hardware"),
    ("JAD", "Consumer Hardware"),
    ("ECH", "Software"),
    ("FOX", "Software"),
    ("GAM", "Banking"),
    ("HEL", "Energy"),
]

RISK_FACTORS = [
    {"key": "supply-chain", "name": "Supply-chain concentration"},
    {"key": "export-controls", "name": "Export controls"},
    {"key": "customer-concentration", "name": "Customer concentration"},
    {"key": "cybersecurity", "name": "Cybersecurity"},
    {"key": "rates", "name": "Interest-rate risk"},
    {"key": "climate", "name": "Climate transition"},
]

DISCLOSES = [
    ("ACM", "supply-chain"),
    ("ACM", "export-controls"),
    ("ACM", "customer-concentration"),
    ("BOR", "supply-chain"),
    ("BOR", "customer-concentration"),
    ("CYG", "supply-chain"),
    ("CYG", "export-controls"),
    ("CYG", "climate"),
    ("DEL", "supply-chain"),
    ("DEL", "customer-concentration"),
    ("ECH", "cybersecurity"),
    ("ECH", "rates"),
    ("FOX", "cybersecurity"),
    ("FOX", "rates"),
    ("GAM", "rates"),
    ("GAM", "cybersecurity"),
    ("HEL", "climate"),
    ("HEL", "rates"),
    ("ION", "export-controls"),
    ("ION", "supply-chain"),
    ("JAD", "supply-chain"),
    ("JAD", "customer-concentration"),
]

PEOPLE = [
    {"person_id": "ada-founder", "name": "Ada Founder"},
    {"person_id": "ben-builder", "name": "Ben Builder"},
    {"person_id": "cara-cloud", "name": "Cara Cloud"},
    {"person_id": "dan-devices", "name": "Dan Devices"},
    {"person_id": "eve-energy", "name": "Eve Energy"},
    {"person_id": "finn-finance", "name": "Finn Finance"},
    {"person_id": "gia-growth", "name": "Gia Growth"},
]

EXEC_OF = [
    ("ada-founder", "ACM", "Chair"),
    ("ada-founder", "BOR", "Director"),
    ("ben-builder", "CYG", "CEO"),
    ("cara-cloud", "FOX", "CEO"),
    ("dan-devices", "JAD", "CEO"),
    ("eve-energy", "HEL", "CFO"),
    ("finn-finance", "GAM", "CEO"),
    ("gia-growth", "ECH", "CEO"),
]

FILINGS = [
    {
        "accession": "0000000001-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-01",
        "ticker": "ACM",
    },
    {
        "accession": "0000000002-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-02",
        "ticker": "BOR",
    },
    {
        "accession": "0000000003-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-03",
        "ticker": "CYG",
    },
    {
        "accession": "0000000004-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-04",
        "ticker": "DEL",
    },
    {
        "accession": "0000000005-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-05",
        "ticker": "ECH",
    },
    {
        "accession": "0000000006-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-06",
        "ticker": "FOX",
    },
    {
        "accession": "0000000007-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-07",
        "ticker": "GAM",
    },
    {
        "accession": "0000000008-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-08",
        "ticker": "HEL",
    },
    {
        "accession": "0000000009-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-09",
        "ticker": "ION",
    },
    {
        "accession": "0000000010-26-000001",
        "form": "10-K",
        "filed_at": "2026-02-10",
        "ticker": "JAD",
    },
]

SUPPLIES = [
    ("CYG", "ACM"),
    ("CYG", "BOR"),
    ("CYG", "ION"),
    ("DEL", "ACM"),
    ("DEL", "BOR"),
    ("DEL", "JAD"),
    ("ACM", "BOR"),
    ("ACM", "JAD"),
    ("ION", "FOX"),
    ("KAI", "CYG"),
    ("KAI", "ION"),
]

COMPETES_WITH = [
    ("ACM", "ION"),
    ("BOR", "JAD"),
    ("ECH", "FOX"),
]

SUBSIDIARY_OF = [
    ("ACML", "ACM"),
    ("BORR", "BOR"),
    ("CYGF", "CYG"),
]

MENTIONS = [
    ("ACM", "CYG"),
    ("ACM", "DEL"),
    ("BOR", "ACM"),
    ("BOR", "JAD"),
    ("CYG", "ACM"),
    ("CYG", "ION"),
    ("ECH", "FOX"),
    ("FOX", "ECH"),
    ("FOX", "ION"),
    ("GAM", "ECH"),
    ("HEL", "GAM"),
    ("ION", "CYG"),
    ("JAD", "BOR"),
    ("JAD", "DEL"),
    ("DEL", "ACM"),
]

SAMPLE_PARAMS: dict[str, object] = {
    "ticker": "ACM",
    "from": "KAI",
    "to": "FOX",
    "limit": 10,
}

SHOW_CONSTRAINTS = (
    "SHOW CONSTRAINTS YIELD name, labelsOrTypes, properties "
    "RETURN name, labelsOrTypes, properties ORDER BY name"
)


def seed_companies(session: Session) -> None:
    session.run(
        """
        UNWIND $rows AS row
        MERGE (company:Company {cik: row.cik})
        SET company.ticker = row.ticker, company.name = row.name
        """,
        rows=COMPANIES,
    ).consume()


def seed_sectors(session: Session) -> None:
    session.run(
        "UNWIND $names AS name MERGE (:Sector {name: name})",
        names=SECTORS,
    ).consume()


def seed_risks(session: Session) -> None:
    session.run(
        """
        UNWIND $rows AS row
        MERGE (risk:RiskFactor {key: row.key})
        SET risk.name = row.name
        """,
        rows=RISK_FACTORS,
    ).consume()


def seed_people(session: Session) -> None:
    session.run(
        """
        UNWIND $rows AS row
        MERGE (person:Person {person_id: row.person_id})
        SET person.name = row.name
        """,
        rows=PEOPLE,
    ).consume()


def seed_filings(session: Session) -> None:
    session.run(
        """
        UNWIND $rows AS row
        MATCH (company:Company {ticker: row.ticker})
        MERGE (filing:Filing {accession: row.accession})
        SET filing.form = row.form, filing.filed_at = date(row.filed_at)
        MERGE (company)-[:FILED]->(filing)
        """,
        rows=FILINGS,
    ).consume()


def seed_operates_in(session: Session) -> None:
    session.run(
        """
        UNWIND $rows AS row
        MATCH (company:Company {ticker: row[0]})
        MATCH (sector:Sector {name: row[1]})
        MERGE (company)-[:OPERATES_IN]->(sector)
        """,
        rows=[list(row) for row in OPERATES_IN],
    ).consume()


def seed_discloses(session: Session) -> None:
    session.run(
        """
        UNWIND $rows AS row
        MATCH (company:Company {ticker: row[0]})
        MATCH (risk:RiskFactor {key: row[1]})
        MERGE (company)-[:DISCLOSES]->(risk)
        """,
        rows=[list(row) for row in DISCLOSES],
    ).consume()


def seed_company_relationships(
    session: Session, rel_type: str, rows: Sequence[tuple[str, str]]
) -> None:
    if rel_type not in RELATIONSHIP_TYPES:
        raise ValueError(f"{rel_type!r} is not in the graph schema")

    session.run(
        f"""
        UNWIND $rows AS row
        MATCH (a:Company {{ticker: row[0]}})
        MATCH (b:Company {{ticker: row[1]}})
        MERGE (a)-[:{rel_type}]->(b)
        """,
        rows=[list(row) for row in rows],
    ).consume()


def seed_executives(session: Session) -> None:
    session.run(
        """
        UNWIND $rows AS row
        MATCH (person:Person {person_id: row[0]})
        MATCH (company:Company {ticker: row[1]})
        MERGE (person)-[role:EXEC_OF]->(company)
        SET role.title = row[2]
        """,
        rows=[list(row) for row in EXEC_OF],
    ).consume()


def seed_mentions(session: Session) -> None:
    session.run(
        """
        UNWIND $rows AS row
        MATCH (filer:Company {ticker: row[0]})-[:FILED]->(filing:Filing)
        MATCH (mentioned:Company {ticker: row[1]})
        MERGE (filing)-[:MENTIONS]->(mentioned)
        """,
        rows=[list(row) for row in MENTIONS],
    ).consume()


def seed(session: Session) -> None:
    seed_companies(session)
    seed_sectors(session)
    seed_risks(session)
    seed_people(session)
    seed_filings(session)
    seed_operates_in(session)
    seed_discloses(session)
    seed_company_relationships(session, "SUPPLIES", SUPPLIES)
    seed_company_relationships(session, "COMPETES_WITH", COMPETES_WITH)
    seed_company_relationships(session, "SUBSIDIARY_OF", SUBSIDIARY_OF)
    seed_executives(session)
    seed_mentions(session)


def reset(session: Session) -> None:
    session.run("MATCH (node) DETACH DELETE node").consume()


def params_for(query: Query, limit: int) -> dict[str, object]:
    values = {**SAMPLE_PARAMS, "limit": limit}
    return {name: values[name] for name in query.params}


def run_all(store: GraphStore, limit: int) -> int:
    failures = 0
    for query in QUERIES:
        rows = store.read(query.cypher, **params_for(query, limit))
        print(f"\n## {query.name}\n{query.description}")
        if not rows:
            print("NO ROWS")
            failures += 1
            continue
        print(tabulate(rows, headers="keys", tablefmt="github"))
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python scripts/graph_smoke.py")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="delete every node before seeding; schema constraints stay",
    )
    parser.add_argument("--limit", type=int, default=10, help="row cap for LIMIT queries")
    args = parser.parse_args(argv)

    settings = get_settings()
    store = graph_store_from_config(settings)
    try:
        create_schema(store.driver, store.database)
        with store.session() as session:
            if args.reset:
                reset(session)
            seed(session)
            constraints = [record.data() for record in session.run(SHOW_CONSTRAINTS)]

        print(f"constraints in {store.database}:")
        print(tabulate(constraints, headers="keys", tablefmt="github"))

        failures = run_all(store, args.limit)
    finally:
        store.close()

    if failures:
        print(f"\n{failures} of {len(QUERIES)} queries returned no rows")
        return 1

    print(f"\nall {len(QUERIES)} queries returned rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
