"""FastAPI app: question in, cited answer out.

POST /ask runs the agent: route the question -> retrieve (dense + BM25 +
rerank) -> fit the passages into 60% of the generator's context -> structured
generation (a validated CitedAnswer) -> the answer with citations back to chunk
IDs. The retriever and generator are built once (lru_cache) and reused; tests
swap them out with dependency_overrides.

No `from __future__ import annotations` here: FastAPI reads these annotations at
runtime, and stringified Depends() annotations break /openapi.json if any name
fails to resolve.
"""

import dataclasses
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI

from sentinel.agent.workflow import build_agent
from sentinel.api.schemas import AskRequest, AskResponse, CitationModel
from sentinel.config import generator_from_config, retriever_from_config
from sentinel.generate.base import Generator
from sentinel.retrieval.base import Retriever


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return retriever_from_config("rerank")


@lru_cache(maxsize=1)
def get_generator() -> Generator:
    return generator_from_config()


app = FastAPI(title="Sentinel")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask(
    request: AskRequest,
    retriever: Annotated[Retriever, Depends(get_retriever)],
    generator: Annotated[Generator, Depends(get_generator)],
) -> AskResponse:
    # No checkpointer: each request is one stateless turn. Compiling is cheap, and
    # building per request keeps dependency_overrides working in the tests.
    state = build_agent(retriever, generator).invoke({"question": request.question, "k": request.k})
    result = state["answer"]
    return AskResponse(
        answer=result.text,
        citations=[CitationModel(**dataclasses.asdict(c)) for c in result.citations],
        route=state["route"],
        retriever=retriever.name,
        generator=generator.name,
    )
