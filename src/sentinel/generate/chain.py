"""The RAG chain, as LCEL expressions.

answer_chain: {"question", "passages"} -> prompt -> the generator's structured
output (a CitedAnswer) -> GeneratedAnswer, with citations back to chunk IDs.
rag_chain: {"question", "k"} -> retrieve k passages, keep the ones that fit the
prompt budget -> answer_chain.
"""

from __future__ import annotations

from operator import itemgetter
from typing import TYPE_CHECKING, Any

from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from sentinel.generate.base import CitedAnswer, GeneratedAnswer, Generator
from sentinel.generate.prompt import PROMPT, citations_for, fit_passages, number

if TYPE_CHECKING:
    from sentinel.retrieval.base import Retriever


def _cite(state: dict[str, Any]) -> GeneratedAnswer:
    answer: CitedAnswer = state["answer"]
    return GeneratedAnswer(answer.answer, citations_for(answer, state["passages"]))


def answer_chain(generator: Generator) -> Runnable[dict[str, Any], GeneratedAnswer]:
    """Input {"question": str, "passages": [...]}, already fitted; output the cited answer."""
    return RunnablePassthrough.assign(
        answer=RunnableParallel(
            question=itemgetter("question"),
            context=lambda x: number(x["passages"]),
        )
        | PROMPT
        | generator.structured(CitedAnswer)
    ) | RunnableLambda(_cite)


def rag_chain(
    retriever: Retriever, generator: Generator
) -> Runnable[dict[str, Any], GeneratedAnswer]:
    """Input {"question": str, "k": int}; output the answer with its citations."""
    return RunnablePassthrough.assign(
        passages=lambda x: fit_passages(
            x["question"], retriever.retrieve(x["question"], x["k"]), generator
        )
    ) | answer_chain(generator)
