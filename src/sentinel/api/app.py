import dataclasses
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI

from sentinel.api.schemas import AskRequest, AskResponse, CitationModel
from sentinel.config import generator_from_config, retriever_from_config
from sentinel.generate.base import Generator
from sentinel.generate.chain import rag_chain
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
    result = rag_chain(retriever, generator).invoke({"question": request.question, "k": request.k})
    return AskResponse(
        answer=result.text,
        citations=[CitationModel(**dataclasses.asdict(c)) for c in result.citations],
        retriever=retriever.name,
        generator=generator.name,
    )
