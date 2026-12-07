"""The question-answering agent, as a LangGraph state machine.

    START -> router -> vector: retrieve -> generate -> END
                    -> graph:  graph_tool -> retrieve
                    -> sql:    sql_tool   -> retrieve

The router asks the generator which tool fits the question. Every node reads the
typed state and returns only the keys it changes; LangGraph merges them.
"""

from __future__ import annotations

import logging
import operator
from typing import TYPE_CHECKING, Annotated, Any, Literal, Required, TypedDict

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from sentinel.generate.base import Citation, GeneratedAnswer, Generator
from sentinel.generate.chain import answer_chain
from sentinel.generate.prompt import fit_passages
from sentinel.retrieval.base import Passage, Retriever

if TYPE_CHECKING:
    from langchain_core.prompt_values import PromptValue
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.types import Checkpointer

logger = logging.getLogger(__name__)

Route = Literal["vector", "graph", "sql"]


class RouteDecision(BaseModel):
    """The router's output: which tool should answer the question."""

    route: Route = Field(description="The one tool best suited to answer the question.")


_ROUTER_SYSTEM = (
    "You route questions about US public companies to the one tool that can answer them.\n\n"
    "vector: what a filing says in its text: risk factors, business descriptions, strategy, "
    "a figure the filing states. Most questions belong here.\n"
    "graph: how companies, people and sectors are connected: suppliers, customers, "
    "competitors, subsidiaries, executives, or any question linking two or more entities.\n"
    "sql: daily stock prices and trading volumes: a price on a date, returns over a "
    "period, the highest volume, price comparisons.\n\n"
    "{format_instructions}"
)

ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _ROUTER_SYSTEM), ("human", "{question}")]
).partial(
    format_instructions=PydanticOutputParser(
        pydantic_object=RouteDecision
    ).get_format_instructions()
)


class Turn(TypedDict):
    question: str
    answer: str


class AgentState(TypedDict, total=False):
    # Inputs: the caller must pass these.
    question: Required[str]
    k: Required[int]
    # Populated by the graph as it runs.
    route: Route
    passages: list[Passage]
    answer: GeneratedAnswer
    history: Annotated[list[Turn], operator.add]


# Every class the state holds. A checkpointer rebuilds only these from saved state
# (anything else comes back as a plain dict), so a tampered checkpoint can't make
# it instantiate arbitrary classes. Add to it when the state gains a type.
STATE_TYPES = (Passage, GeneratedAnswer, Citation)


def memory_checkpointer() -> InMemorySaver:
    """An in-process checkpointer for the agent: for notebooks and tests, not servers."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))


def _default_route(prompt: PromptValue) -> RouteDecision:
    logger.warning("router reply was unusable; routing to vector")
    return RouteDecision(route="vector")


def _dispatch(state: AgentState) -> Route:
    return state.get("route", "vector")


def _not_built(state: AgentState) -> dict[str, Any]:
    # shortcut: the graph and SQL tools don't exist yet, so their questions fall
    # through to vector retrieval and still get an answer. Replace each with its tool.
    return {}


def build_agent(
    retriever: Retriever, generator: Generator, checkpointer: Checkpointer = None
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Compile the agent. Invoke it with {"question": str, "k": int}.

    With a checkpointer (memory_checkpointer() in-process), pass
    {"configurable": {"thread_id": ...}} in the config: state is saved after every
    step, and one thread's history carries across turns.
    """
    # A reply that isn't a valid RouteDecision (OutputParserException) or hits the
    # token cap (ValueError) falls back to vector; network and auth errors still raise.
    classify = ROUTER_PROMPT | generator.structured(RouteDecision).with_fallbacks(
        [RunnableLambda(_default_route)], exceptions_to_handle=(ValueError,)
    )
    answer = answer_chain(generator)

    def router(state: AgentState) -> dict[str, Any]:
        return {"route": classify.invoke({"question": state["question"]}).route}

    def retrieve(state: AgentState) -> dict[str, Any]:
        found = retriever.retrieve(state["question"], state["k"])
        return {"passages": fit_passages(state["question"], found, generator)}

    def generate(state: AgentState) -> dict[str, Any]:
        passages = state.get("passages", [])
        result = answer.invoke({"question": state["question"], "passages": passages})
        turn: Turn = {"question": state["question"], "answer": result.text}
        return {"answer": result, "history": [turn]}

    builder: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)
    builder.add_node("router", router)
    builder.add_node("graph_tool", _not_built)
    builder.add_node("sql_tool", _not_built)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router", _dispatch, {"vector": "retrieve", "graph": "graph_tool", "sql": "sql_tool"}
    )
    builder.add_edge("graph_tool", "retrieve")
    builder.add_edge("sql_tool", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    return builder.compile(checkpointer=checkpointer)
