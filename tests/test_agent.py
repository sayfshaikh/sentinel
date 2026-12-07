"""The agent graph: routing, the stub branches, the router fallback, checkpointing."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from pydantic import BaseModel

from sentinel.agent.workflow import (
    AgentState,
    Route,
    RouteDecision,
    build_agent,
    memory_checkpointer,
)
from sentinel.generate.base import Citation, CitedAnswer, GeneratedAnswer
from sentinel.retrieval.base import Passage

if TYPE_CHECKING:
    from langchain_core.prompt_values import PromptValue
    from langgraph.graph.state import CompiledStateGraph


class FakeRetriever:
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def retrieve(self, query: str, k: int) -> list[Passage]:
        self.calls.append(query)
        text = "Apple had 166,000 employees."
        return [Passage("c1", 1.0, "d/1", 0, len(text), text)][:k]


class FakeGenerator:
    """Answers each schema with a fixed object; route=None makes the router reply unusable."""

    def __init__(self, route: Route | None = "vector") -> None:
        self.name = "fake-llm"
        self.context_limit = 10_000
        self.route = route

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        return prompt[:max_new_tokens]

    def structured[T: BaseModel](self, schema: type[T]) -> Runnable[PromptValue, T]:
        def reply(_: PromptValue) -> T:
            if schema is RouteDecision:
                route = self.route
                if route is None:
                    raise OutputParserException("not JSON")
                if route == "vector":
                    decision = RouteDecision(route="vector")
                elif route == "graph":
                    decision = RouteDecision(route="graph")
                else:
                    decision = RouteDecision(route="sql")
                return cast("T", decision)
            return cast("T", CitedAnswer(answer="About 166,000 [1].", sources=[1]))

        return RunnableLambda(reply)


def _nodes_visited(
    agent: CompiledStateGraph[AgentState, None, AgentState, AgentState], question: str
) -> list[str]:
    updates = agent.stream({"question": question, "k": 3}, stream_mode="updates")
    return [node for update in updates for node in update]


def test_vector_question_flows_router_retrieve_generate() -> None:
    retriever = FakeRetriever()
    agent = build_agent(retriever, FakeGenerator("vector"))
    assert _nodes_visited(agent, "How many employees?") == ["router", "retrieve", "generate"]
    state = agent.invoke({"question": "How many employees?", "k": 3})
    assert state["route"] == "vector"
    assert state["answer"].text == "About 166,000 [1]."
    assert [c.chunk_id for c in state["answer"].citations] == ["c1"]
    assert retriever.calls == ["How many employees?"] * 2


@pytest.mark.parametrize("route", ["graph", "sql"])
def test_unbuilt_tools_fall_through_to_vector(route: Route) -> None:
    agent = build_agent(FakeRetriever(), FakeGenerator(route))
    assert _nodes_visited(agent, "q") == ["router", f"{route}_tool", "retrieve", "generate"]
    state = agent.invoke({"question": "q", "k": 3})
    assert state["route"] == route and state["answer"].citations


def test_unusable_router_reply_falls_back_to_vector() -> None:
    state = build_agent(FakeRetriever(), FakeGenerator(None)).invoke({"question": "q", "k": 3})
    assert state["route"] == "vector" and state["answer"].text


def test_checkpointer_keeps_history_per_thread_and_restores_types() -> None:
    agent = build_agent(FakeRetriever(), FakeGenerator(), checkpointer=memory_checkpointer())
    one: RunnableConfig = {"configurable": {"thread_id": "one"}}
    agent.invoke({"question": "first?", "k": 3}, one)
    agent.invoke({"question": "second?", "k": 3}, one)
    saved = agent.get_state(one).values
    assert [t["question"] for t in saved["history"]] == ["first?", "second?"]
    # restored as the real classes, not dicts: STATE_TYPES covers the state
    assert isinstance(saved["answer"], GeneratedAnswer)
    assert isinstance(saved["answer"].citations[0], Citation)
    assert isinstance(saved["passages"][0], Passage)

    two: RunnableConfig = {"configurable": {"thread_id": "two"}}
    agent.invoke({"question": "other?", "k": 3}, two)
    assert [t["question"] for t in agent.get_state(two).values["history"]] == ["other?"]
