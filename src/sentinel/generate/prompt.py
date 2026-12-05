from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from sentinel.generate.base import Citation, CitedAnswer, Generator
from sentinel.retrieval.base import Passage

if TYPE_CHECKING:
    from sentinel.retrieval.base import Passage

PROMPT_BUDGET = 0.6

_SYSTEM = (
    "You answer questions about SEC filings using only the numbered context the user "
    "gives you. Cite every claim with its source marker, like [1] or [2]. If the "
    "context does not contain the answer, say so. Do not use outside knowledge.\n\n"
    "{format_instructions}"
)
_HUMAN = "Context:\n{context}\n\nQuestion: {question}"

PROMPT = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)]).partial(
    format_instructions=PydanticOutputParser(pydantic_object=CitedAnswer).get_format_instructions()
)

_MARKER = re.compile(r"\[(\d+)\]")


def number(passages: Sequence[Passage]) -> str:
    """The context block: each passage under its [n] marker and chunk ID."""
    return "\n\n".join(
        f"[{n}] (chunk {p.chunk_id})\n{p.text}" for n, p in enumerate(passages, start=1)
    )


def _prompt_tokens(question: str, passages: Sequence[Passage], generator: Generator) -> int:
    messages = PROMPT.format_messages(question=question, context=number(passages))
    return generator.count_tokens("\n\n".join(str(m.content) for m in messages))


def fit_passages(question: str, passages: Sequence[Passage], generator: Generator) -> list[Passage]:
    """The passages (best-first) that keep the prompt under 60% of the budget."""
    budget = int(PROMPT_BUDGET * generator.context_limit)
    kept: list[Passage] = []
    for passage in passages:
        if kept and _prompt_tokens(question, [*kept, passage], generator) > budget:
            break
        kept.append(passage)
    tokens = _prompt_tokens(question, kept, generator)
    assert tokens <= budget, (
        f"prompt is {tokens} tokens, over the {budget}-token budget "
        f"({PROMPT_BUDGET:.0%} of {generator.context_limit}); lower k or raise "
        "SENTINEL_GENERATOR_CONTEXT"
    )
    return kept


def citations_for(answer: CitedAnswer, kept: Sequence[Passage]) -> list[Citation]:
    cited = {*answer.sources, *(int(m) for m in _MARKER.findall(answer.answer))}
    used = sorted(n for n in cited if 1 <= n <= len(kept))

    return [
        Citation(
            marker=n,
            chunk_id=kept[n - 1].chunk_id,
            doc_id=kept[n - 1].doc_id,
            start_char=kept[n - 1].start_char,
            end_char=kept[n - 1].end_char,
        )
        for n in used or range(1, len(kept) + 1)
    ]
