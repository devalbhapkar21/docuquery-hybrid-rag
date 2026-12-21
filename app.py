"""FastAPI server. Run locally with: uvicorn app:app --reload"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ingest import get_vectorstore, ingest
from qa import answer_question
from retriever import build_retriever


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    document: str
    page: int
    start_index: int
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup: make sure the index exists, then load the retriever"""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")
    if not get_vectorstore().get(limit=1)["ids"]:  # normally built beforehand by ingest.py
        ingest()
    app.state.retriever = build_retriever()
    yield


app = FastAPI(title="PDF RAG Chatbot", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def root():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


# Plain "def" (not async): FastAPI runs it in a thread, so slow OpenAI calls don't block others
@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request):
    answer, docs = answer_question(request.app.state.retriever, body.question)
    sources = [
        Source(
            document=Path(d.metadata["source"]).name,
            page=d.metadata["page"] + 1,
            start_index=d.metadata["start_index"],
            snippet=d.page_content[:200].replace("\n", " "),
        )
        for d in docs
    ]
    return AskResponse(answer=answer, sources=sources)
