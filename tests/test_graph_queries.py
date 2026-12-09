"""Static checks on the ten graph queries: names, read-only, parameters."""

from __future__ import annotations

import re

import pytest

from sentinel.graph.queries import QUERIES, QUERIES_BY_NAME, get_query

EXPECTED_NAMES = (
    "shared_supplier",
    "upstream_chain",
    "multi_company_executives",
    "peer_risk_overlap",
    "risk_cooccurrence",
    "competitor_supplier_overlap",
    "ownership_chain",
    "third_party_mentions",
    "supply_degree",
    "shortest_supply_path",
)

PARAM = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
WRITE = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL)\b",
    re.IGNORECASE,
)


def test_ten_queries_with_the_expected_names() -> None:
    assert tuple(query.name for query in QUERIES) == EXPECTED_NAMES
    assert len(QUERIES_BY_NAME) == len(QUERIES)


def test_queries_are_read_only() -> None:
    for query in QUERIES:
        assert not WRITE.search(query.cypher), query.name


def test_declared_params_match_the_cypher() -> None:
    for query in QUERIES:
        assert set(query.params) == set(PARAM.findall(query.cypher)), query.name


def test_every_query_has_a_description() -> None:
    assert all(query.description for query in QUERIES)


def test_get_query_rejects_unknown_names() -> None:
    with pytest.raises(KeyError, match="unknown graph query"):
        get_query("not_a_query")
