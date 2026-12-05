from __future__ import annotations

import json
from typing import Any, cast

import httpx
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from sentinel.generate.base import CitedAnswer, structured_runnable
from sentinel.generate.chain import rag_chain
from sentinel.generate.cloud import ChatAPIGenerator
from sentinel.generate.prompt import (
    PROMPT,
    PROMPT_BUDGET,
    citations_for,
    fit_passages,
    number,
)
from sentinel.retrieval.base import Passage

APPLE = CitedAnswer(answer="Apple had about 166,000 employees [1].", sources=[1])


class WordGen:
    def __init__(self, context_limit: int = 10_000, reply: CitedAnswer = APPLE) -> None:
        self.name = "word"
        self.context_limit = context_limit
        self.reply = reply
        self.prompts: list[Any] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def structured[T: BaseModel](self, schema: type[T]) -> Runnable[PromptValue, T]:
        def answer(prompt: PromptValue) -> T:
            self.prompts.append(prompt)
            return cast("T", self.reply)

        return RunnableLambda(answer)


class FakeRetriever:
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, k: int) -> list[Passage]:
        self.calls.append((query, k))
        pool = [_passage("c1", "Apple had 166,000 employees."), _passage("c2", "Revenue grew.")]
        return pool[:k]


def _passage(cid: str, text: str) -> Passage:
    return Passage(cid, 1.0, f"d/{cid}", 0, len(text), text)


def test_fit_passages_stays_under_budget_best_first() -> None:
    passages = [_passage(str(i), "word " * 50) for i in range(20)]
    gen: Any = WordGen(context_limit=1000)  # budget = 600 words, far less than 20 x 50
    kept = fit_passages("how many?", passages, gen)
    rendered = PROMPT.format_messages(question="how many?", context=number(kept))
    assert sum(gen.count_tokens(str(m.content)) for m in rendered) <= PROMPT_BUDGET * 1000
    assert 0 < len(kept) < len(passages)  # some dropped to fit
    assert [p.chunk_id for p in kept] == [str(i) for i in range(len(kept))]  # best-first


def test_prompt_numbers_passages_and_fills_format_instructions() -> None:
    context = number([_passage("a", "alpha"), _passage("b", "bravo")])
    assert "[1] (chunk a)\nalpha" in context and "[2] (chunk b)\nbravo" in context
    assert set(PROMPT.input_variables) == {"question", "context"}  # the partial filled the rest
    system, human = PROMPT.format_messages(question="q?", context=context)
    assert '"sources"' in str(system.content)  # the JSON schema is in the instructions
    assert str(human.content).endswith("Question: q?")


def test_citations_come_from_sources_deduped() -> None:
    kept = [_passage("a", "x"), _passage("b", "y"), _passage("c", "z")]
    cites = citations_for(
        CitedAnswer(answer="166,000 [2], up from last year [2].", sources=[2]), kept
    )
    assert [c.marker for c in cites] == [2]
    assert cites[0].chunk_id == "b" and cites[0].doc_id == "d/b"


def test_citations_use_inline_markers_when_sources_is_empty() -> None:
    kept = [_passage("a", "x"), _passage("b", "y"), _passage("c", "z")]
    cites = citations_for(CitedAnswer(answer="see [3]", sources=[]), kept)
    assert [c.chunk_id for c in cites] == ["c"]


def test_citations_ignore_out_of_range_and_fall_back_to_all() -> None:
    kept = [_passage("a", "x"), _passage("b", "y")]
    cites = citations_for(CitedAnswer(answer="see [9]", sources=[5]), kept)
    assert [c.chunk_id for c in cites] == ["a", "b"]


def test_rag_chain_end_to_end() -> None:
    retriever = FakeRetriever()
    gen: Any = WordGen()
    result = rag_chain(retriever, gen).invoke({"question": "How many employees?", "k": 2})
    assert retriever.calls == [("How many employees?", 2)]
    assert "166,000" in result.text
    assert [c.chunk_id for c in result.citations] == ["c1"]  # only [1] was cited
    human = gen.prompts[0].to_messages()[-1].content
    assert "[1] (chunk c1)" in human and "[2] (chunk c2)" in human


def test_structured_runnable_parses_fenced_json_and_sends_roles() -> None:
    seen: list[list[dict[str, Any]]] = []

    def chat(messages: list[dict[str, Any]], schema: type[BaseModel]) -> str:
        seen.append(messages)
        return '```json\n{"answer": "It grew [1].", "sources": [1]}\n```'

    prompt = PROMPT.invoke({"question": "Did revenue grow?", "context": "[1] (chunk c)\nIt grew."})
    answer = structured_runnable(chat, CitedAnswer).invoke(prompt)
    assert answer == CitedAnswer(answer="It grew [1].", sources=[1])
    assert [m["role"] for m in seen[0]] == ["system", "user"]


def test_structured_runnable_rejects_a_reply_that_is_not_the_schema() -> None:
    runnable = structured_runnable(lambda messages, schema: "Sure! It grew.", CitedAnswer)
    with pytest.raises(OutputParserException):
        runnable.invoke(PROMPT.invoke({"question": "q", "context": "c"}))


def _api(reply: dict[str, Any], sent: list[dict[str, Any]], **kwargs: Any) -> ChatAPIGenerator:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(
            {
                "url": str(request.url),
                "auth": request.headers["authorization"],
                "body": json.loads(request.content),
            }
        )
        return httpx.Response(200, json={"choices": [reply]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return ChatAPIGenerator("https://api.example/v1/", "k3y", "m", client=client, **kwargs)


def test_cloud_requests_json_schema_output() -> None:
    sent: list[dict[str, Any]] = []
    content = json.dumps({"answer": "Yes [1].", "sources": [1]})
    gen = _api({"message": {"content": content}, "finish_reason": "stop"}, sent)
    answer = gen.structured(CitedAnswer).invoke(PROMPT.invoke({"question": "q", "context": "c"}))
    assert answer.sources == [1]
    [request] = sent
    assert request["url"] == "https://api.example/v1/chat/completions"
    assert request["auth"] == "Bearer k3y"
    body = request["body"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["name"] == "CitedAnswer"
    assert body["reasoning_effort"] == "low" and body["max_tokens"] == 1024
    assert "temperature" not in body  # unset: the provider's default
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_cloud_reports_the_token_cap_and_omits_unset_options() -> None:
    sent: list[dict[str, Any]] = []
    gen = _api(
        {"message": {"content": '{"answer": "Ye'}, "finish_reason": "length"},
        sent,
        reasoning_effort=None,
        temperature=1.0,
    )
    with pytest.raises(ValueError, match="SENTINEL_GENERATOR_MAX_NEW_TOKENS"):
        gen.structured(CitedAnswer).invoke(PROMPT.invoke({"question": "q", "context": "c"}))
    body = sent[0]["body"]
    assert "reasoning_effort" not in body and body["temperature"] == 1.0
