"""The ten graph questions Day 10 promises, as named, parameterised queries.

Every query is read-only, and every value that varies is a ``$parameter``.
Cypher cannot parameterise a label, relationship type, or property name, so
the only interpolated text is the fixed schema in this module.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Query:
    name: str
    description: str
    cypher: str
    params: tuple[str, ...] = ()


QUERIES: tuple[Query, ...] = (
    Query(
        name="shared_supplier",
        description="Companies that share at least one supplier with the target.",
        params=("ticker",),
        cypher="""
MATCH (supplier:Company)-[:SUPPLIES]->(target:Company {ticker: $ticker})
MATCH (supplier)-[:SUPPLIES]->(peer:Company)
WHERE peer <> target
RETURN peer.ticker AS ticker,
       peer.name AS name,
       collect(DISTINCT supplier.ticker) AS shared_suppliers,
       count(DISTINCT supplier) AS shared_count
ORDER BY shared_count DESC, ticker
""".strip(),
    ),
    Query(
        name="upstream_chain",
        description="Upstream suppliers one and two hops away from the target.",
        params=("ticker",),
        cypher="""
MATCH path = (target:Company {ticker: $ticker})<-[:SUPPLIES*1..2]-(upstream:Company)
RETURN upstream.ticker AS ticker,
       upstream.name AS name,
       length(path) AS hops,
       [node IN nodes(path) | node.ticker] AS chain
ORDER BY hops, ticker
""".strip(),
    ),
    Query(
        name="multi_company_executives",
        description="People who hold an executive role at more than one company.",
        params=(),
        cypher="""
MATCH (person:Person)-[:EXEC_OF]->(company:Company)
WITH person, collect(DISTINCT company.ticker) AS companies
WHERE size(companies) > 1
RETURN person.name AS person,
       person.person_id AS person_id,
       companies,
       size(companies) AS company_count
ORDER BY company_count DESC, person
""".strip(),
    ),
    Query(
        name="peer_risk_overlap",
        description="Same-sector companies that disclose the same risk factor.",
        params=(),
        cypher="""
MATCH (a:Company)-[:OPERATES_IN]->(sector:Sector)<-[:OPERATES_IN]-(b:Company)
MATCH (a)-[:DISCLOSES]->(risk:RiskFactor)<-[:DISCLOSES]-(b)
WHERE a.cik < b.cik
RETURN sector.name AS sector,
       risk.name AS risk,
       a.ticker AS company_a,
       b.ticker AS company_b
ORDER BY sector, risk, company_a, company_b
""".strip(),
    ),
    Query(
        name="risk_cooccurrence",
        description="Risk-factor pairs that appear together most often across companies.",
        params=("limit",),
        cypher="""
MATCH (company:Company)-[:DISCLOSES]->(a:RiskFactor)
MATCH (company)-[:DISCLOSES]->(b:RiskFactor)
WHERE a.key < b.key
RETURN a.name AS risk_a,
       b.name AS risk_b,
       count(DISTINCT company) AS companies
ORDER BY companies DESC, risk_a, risk_b
LIMIT $limit
""".strip(),
    ),
    Query(
        name="competitor_supplier_overlap",
        description="Competitors that also share at least one supplier with the target.",
        params=("ticker",),
        cypher="""
MATCH (target:Company {ticker: $ticker})-[:COMPETES_WITH]-(peer:Company)
MATCH (supplier:Company)-[:SUPPLIES]->(target)
MATCH (supplier)-[:SUPPLIES]->(peer)
RETURN peer.ticker AS ticker,
       peer.name AS name,
       collect(DISTINCT supplier.ticker) AS shared_suppliers
ORDER BY ticker
""".strip(),
    ),
    Query(
        name="ownership_chain",
        description="Subsidiaries up to three levels below the target company.",
        params=("ticker",),
        cypher="""
MATCH path = (descendant:Company)-[:SUBSIDIARY_OF*1..3]->(ancestor:Company {ticker: $ticker})
RETURN descendant.ticker AS ticker,
       descendant.name AS name,
       length(path) AS hops,
       [node IN nodes(path) | node.name] AS chain
ORDER BY hops, ticker
""".strip(),
    ),
    Query(
        name="third_party_mentions",
        description="Filings that mention the target but were filed by another company.",
        params=("ticker", "limit"),
        cypher="""
MATCH (filer:Company)-[:FILED]->(filing:Filing)-[:MENTIONS]->(mentioned:Company {ticker: $ticker})
WHERE filer <> mentioned
RETURN filing.accession AS accession,
       filing.form AS form,
       filing.filed_at AS filed_at,
       filer.ticker AS filer
ORDER BY filed_at DESC, accession
LIMIT $limit
""".strip(),
    ),
    Query(
        name="supply_degree",
        description="Companies with the most supply relationships, in either direction.",
        params=("limit",),
        cypher="""
MATCH (company:Company)-[link:SUPPLIES]-()
RETURN company.ticker AS ticker,
       company.name AS name,
       count(link) AS supply_links
ORDER BY supply_links DESC, ticker
LIMIT $limit
""".strip(),
    ),
    Query(
        name="shortest_supply_path",
        description="Shortest supply or competition path between two companies.",
        params=("from", "to"),
        cypher="""
MATCH (a:Company {ticker: $from}), (b:Company {ticker: $to})
MATCH path = shortestPath((a)-[:SUPPLIES|COMPETES_WITH*1..6]-(b))
RETURN [node IN nodes(path) | node.ticker] AS companies,
       [rel IN relationships(path) | type(rel)] AS relationships,
       length(path) AS hops
""".strip(),
    ),
)

QUERIES_BY_NAME: dict[str, Query] = {query.name: query for query in QUERIES}


def get_query(name: str) -> Query:
    try:
        return QUERIES_BY_NAME[name]
    except KeyError:
        raise KeyError(
            f"unknown graph query {name!r}; expected one of {sorted(QUERIES_BY_NAME)}"
        ) from None
