from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from langchain_core.messages import convert_to_openai_messages
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from langchain_core.prompt_values import PromptValue

Chat = Callable[[list[dict[str, Any]], type[BaseModel]], str]


class CitedAnswer(BaseModel):
    """What the model must return when answering from numbered passages"""

    answer: str = Field(description="The answer, citing passages inline like [1] or [2].")
    sources: list[int] = Field(description="The numbers of the passages the answer relies on.")


@dataclass(frozen=True, slots=True)
class Citation:
    marker: int
    chunk_id: str
    doc_id: str
    start_char: int
    end_char: int


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    text: str
    citations: list[Citation]


class Generator(Protocol):
    name: str
    context_limit: int

    def count_tokens(self, text: str) -> int: ...

    def generate(self, prompt: str, max_new_tokens: int) -> str: ...

    def structured[T: BaseModel](self, schema: type[T]) -> Runnable[PromptValue, T]: ...


def structured_runnable[T: BaseModel](chat: Chat, schema: type[T]) -> Runnable[PromptValue, T]:
    """Prompt -> one chat call -> the reply parsed and validated as `schema`.

    Every backend shares this parsing path: PydanticOutputParser strips ```json
    fences and raises OutputParserException when the reply isn't valid for the
    schema, so a bad answer fails loudly instead of reaching the caller as text.
    """

    def call(prompt: PromptValue) -> str:
        return chat(convert_to_openai_messages(prompt.to_messages()), schema)

    return RunnableLambda(call) | PydanticOutputParser(pydantic_object=schema)
