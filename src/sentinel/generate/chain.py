from __future__ import annotations

from operator import itemgetter
from typing import TYPE_CHECKING, Any, cast

from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel, RunnablePassthrough

from sentinel.generate.base import CitedAnswer, GeneratedAnswer, Generator
from sentinel.generate.prompt import PROMPT, citations_for, fit_passages, number

if TYPE_CHECKING:
    from sentinel.retrieval.base import Retriever


def _cite(state: dict[str, Any]) -> GeneratedAnswer:
    answer: CitedAnswer = state["answer"]
    return GeneratedAnswer(answer.answer, citations_for(answer, state["passages"]))


def rag_chain(
    retriever: Retriever, generator: Generator
) -> Runnable[dict[str, Any], GeneratedAnswer]:
    return cast(
        "Runnable[dict[str, Any], GeneratedAnswer]",
        RunnablePassthrough.assign(
            passages=lambda x: fit_passages(
                x["question"], retriever.retrieve(x["question"], x["k"]), generator
            )
        )
        | RunnablePassthrough.assign(
            answer=RunnableParallel(
                question=itemgetter("question"),
                context=lambda x: number(x["passages"]),
            )
            | PROMPT
            | generator.structured(CitedAnswer)
        )
        | RunnableLambda(_cite),
    )
