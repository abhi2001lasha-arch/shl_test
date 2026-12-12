"""FastAPI entry point: GET /health and POST /chat (schema per the SHL starter-repo contract)."""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .agent import Agent, Msg
from .catalog import load_catalog
from .llm import LLM
from .retrieval import Retriever, VectorIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


class HealthResponse(BaseModel):
    status: str


_state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    catalog = load_catalog()
    llm = LLM()
    vectors = VectorIndex(catalog, llm)
    retriever = Retriever(catalog, vectors)
    _state["agent"] = Agent(catalog, retriever, llm)
    # Loading/building the vector index never blocks readiness: BM25 serves until it is ready.
    threading.Thread(target=vectors.load_or_build, daemon=True).start()
    log.info("ready: %d catalog items", len(catalog))
    yield


app = FastAPI(title="SHL Assessment Recommender", lifespan=lifespan)


UI_FILE = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    """Small chat page for manual testing; it calls POST /chat with the full history like the evaluator."""
    return FileResponse(UI_FILE)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


FALLBACK_REPLY = (
    "Sorry, I hit a problem preparing that answer. Could you tell me again what role you're hiring for "
    "and what you'd like to assess?"
)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    msgs = [Msg(role=m.role, content=m.content) for m in req.messages]
    try:
        out = await run_in_threadpool(_state["agent"].respond, msgs)
        return ChatResponse(**out)
    except Exception:  # noqa: BLE001 - never return a non-contract response
        log.exception("chat failed")
        return ChatResponse(reply=FALLBACK_REPLY, recommendations=[], end_of_conversation=False)
