"""GraphStore lifecycle and transaction helpers, with a fake driver."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, cast

import pytest

from sentinel.graph.client import GraphStore

if TYPE_CHECKING:
    from neo4j import Driver


class FakeRecord:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def data(self) -> dict[str, Any]:
        return self._data


class FakeResult:
    def __init__(self, records: list[FakeRecord]) -> None:
        self.records = records
        self.consumed = False

    def __iter__(self) -> Iterator[FakeRecord]:
        return iter(self.records)

    def consume(self) -> None:
        self.consumed = True


class FakeTransaction:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def run(self, query: str, params: dict[str, Any]) -> FakeResult:
        self.calls.append((query, params))
        return FakeResult([FakeRecord({"ok": True})])


class FakeSession:
    def __init__(self) -> None:
        self.tx = FakeTransaction()
        self.closed = False

    def execute_read(self, work: Callable[[FakeTransaction], Any]) -> Any:
        return work(self.tx)

    def execute_write(self, work: Callable[[FakeTransaction], Any]) -> Any:
        return work(self.tx)

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.closed = True


class FakeDriver:
    def __init__(self) -> None:
        self.session_obj = FakeSession()
        self.databases: list[str | None] = []
        self.closed = False
        self.verified = False

    def session(self, database: str | None = None) -> FakeSession:
        self.databases.append(database)
        return self.session_obj

    def verify_connectivity(self) -> None:
        self.verified = True

    def close(self) -> None:
        self.closed = True


def test_read_returns_records_and_uses_the_database() -> None:
    driver = FakeDriver()
    store = GraphStore(cast("Driver", driver), "testdb")

    assert store.read("RETURN 1", x=1) == [{"ok": True}]
    assert driver.databases == ["testdb"]
    assert driver.session_obj.tx.calls == [("RETURN 1", {"x": 1})]


def test_write_consumes_the_result() -> None:
    driver = FakeDriver()
    store = GraphStore(cast("Driver", driver), "testdb")

    store.write("CREATE (n)", name="x")
    assert driver.session_obj.tx.calls == [("CREATE (n)", {"name": "x"})]


def test_context_manager_closes_the_driver() -> None:
    driver = FakeDriver()
    with GraphStore(cast("Driver", driver), "testdb"):
        pass
    assert driver.closed


def test_connect_verifies_connectivity(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = FakeDriver()
    calls: list[tuple[str, tuple[str, str]]] = []

    def fake_driver(uri: str, auth: tuple[str, str]) -> FakeDriver:
        calls.append((uri, auth))
        return driver

    monkeypatch.setattr("sentinel.graph.client.GraphDatabase.driver", fake_driver)

    store = GraphStore.connect("bolt://example:7687", "user", "secret", "testdb")
    assert store.driver is cast("Driver", driver)
    assert driver.verified
    assert calls == [("bolt://example:7687", ("user", "secret"))]
