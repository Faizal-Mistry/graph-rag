"""FastAPI backend: the GraphRAG engine, graph exploration and agent memory over HTTP.

Run it together with the frontend:   python main.py serve
Or on its own:                       uvicorn graphrag_app.api:app --app-dir src
Interactive documentation:           http://127.0.0.1:8000/docs

There is no login: `user` only selects a memory. Keep it on 127.0.0.1.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import queue
import threading
import warnings
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any, Literal

import neo4j
from fastapi import Depends, FastAPI, HTTPException, Path, Query
from fastapi.responses import StreamingResponse
from neo4j.exceptions import DriverError, Neo4jError
from neo4j_graphrag.exceptions import RateLimitError
from pydantic import BaseModel, Field
from tenacity import RetryError

from . import explore
from .clients import create_driver
from .config import ConfigError, Settings, get_settings
from .memory import MemoryStore, Step
from .qa import Answer, GraphRAGEngine

# neo4j-graphrag warns about a default that changes in 2.0; we always pass it.
warnings.filterwarnings("ignore", category=DeprecationWarning, module="neo4j_graphrag")
logging.getLogger("neo4j").setLevel(logging.ERROR)
logger = logging.getLogger("graphrag_app.api")


class Backend:
    """One driver and one engine for the whole server, created on first use.

    Creating them lazily lets the API start, and report what is wrong, when
    the Aura instance is paused or .env is incomplete.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._driver: neo4j.Driver | None = None
        self._engine: GraphRAGEngine | None = None

    @property
    def settings(self) -> Settings:
        return get_settings()

    @property
    def driver(self) -> neo4j.Driver:
        with self._lock:
            if self._driver is None:
                self._driver = create_driver(self.settings)
            return self._driver

    @property
    def engine(self) -> GraphRAGEngine:
        driver = self.driver
        with self._lock:
            if self._engine is None:
                self._engine = GraphRAGEngine(driver, self.settings, use_memory=True)
            return self._engine

    def memory(self, user: str) -> MemoryStore:
        settings = dataclasses.replace(self.settings, memory_user=user)
        return MemoryStore(self.driver, settings, self.engine.memory.embedder)

    def close(self) -> None:
        if self._driver:
            self._driver.close()


backend = Backend()


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    backend.close()


app = FastAPI(
    title="10-K Graph API",
    description="GraphRAG over SEC 10-K filings and institutional holdings, with agent memory.",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------- errors
def explain(exc: Exception) -> tuple[int, str]:
    """HTTP status and a message a user can act on."""
    if isinstance(exc, ConfigError):
        return 503, str(exc)
    if isinstance(exc, (RetryError, RateLimitError)) or "RESOURCE_EXHAUSTED" in str(exc):
        return 429, (
            "Gemini's free quota is used up for now. Wait for it to reset, or set another "
            "GEMINI_MODEL in .env and restart."
        )
    if "503 UNAVAILABLE" in str(exc):
        return 503, "Gemini is overloaded right now. Try again in a minute."
    if isinstance(exc, (DriverError, Neo4jError)):
        return 503, "Can't reach Neo4j. Check in the Aura console that the instance is running."
    return 500, f"Something went wrong ({type(exc).__name__}). The server log has the details."


def _handle(_, exc: Exception):
    from fastapi.responses import JSONResponse

    status, message = explain(exc)
    logger.error("request failed", exc_info=exc)
    return JSONResponse(status_code=status, content={"detail": message})


for _error in (ConfigError, DriverError, Neo4jError):
    app.add_exception_handler(_error, _handle)


# --------------------------------------------------------------------- models
UserId = Annotated[str, Path(min_length=1, max_length=64, description="Whose memory to use")]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    user: str = Field("default", min_length=1, max_length=64)
    conversation_id: str | None = Field(None, description="Continue this conversation; empty starts a new one")
    mode: Literal["auto", "vector", "graph", "hybrid", "text2cypher"] = "auto"
    top_k: int = Field(5, ge=1, le=20)
    use_memory: bool = True


class FeedbackRequest(BaseModel):
    feedback: Literal["good", "bad"] | None


# ------------------------------------------------------------------ answering
def _step_payload(step: Step) -> dict[str, Any]:
    return {**asdict(step), "chunks": len(step.chunks)}


def _answer_payload(answer: Answer, conversation_id: str | None) -> dict[str, Any]:
    items = answer.retriever_result.items if answer.retriever_result else []
    if answer.cypher:
        rows, passages = [i.metadata for i in items[1:]], []  # the first item is the query itself
    else:
        rows = []
        passages = [
            {
                "text": str(i.content).split("Passage:\n", 1)[-1].split("\nRelated facts from", 1)[0],
                **{k: (i.metadata or {}).get(k) for k in ("source", "score", "filer")},
            }
            for i in items
        ]
    return {
        "answer": answer.answer,
        "mode": answer.mode,
        "routed_by": answer.routed_by,
        "standalone_question": answer.standalone_question,
        "cypher": answer.cypher,
        "rows": rows,
        "passages": passages,
        "notes": answer.notes,
        "remembered": [{"kind": m.kind, "text": m.text} for m in answer.remembered],
        "forgotten": [{"kind": m.kind, "text": m.text} for m in answer.forgotten],
        "steps": [_step_payload(s) for s in answer.steps],
        "trace_id": answer.trace_id,
        "conversation_id": conversation_id,
        "duration_ms": answer.duration_ms,
    }


def _prepare(request: AskRequest) -> Callable[[Callable[[Step], None] | None], dict[str, Any]]:
    """Check the request, then return a function that answers it."""
    memory = None
    if request.use_memory:
        memory = backend.memory(request.user)
        if request.conversation_id and not memory.open_conversation(request.conversation_id):
            raise HTTPException(404, "This conversation doesn't exist for this user.")
    engine = backend.engine.with_memory(memory)

    def answer(on_step: Callable[[Step], None] | None = None) -> dict[str, Any]:
        result = engine.ask(request.question, mode=request.mode, top_k=request.top_k, on_step=on_step)
        # A turn that could not be saved has no stored conversation to continue.
        saved = memory.conversation_id if memory and result.trace_id else request.conversation_id
        return _answer_payload(result, saved)

    return answer


@app.post("/api/ask", tags=["answers"])
def ask(request: AskRequest) -> dict[str, Any]:
    """Answer a question. Returns when the answer is complete."""
    answer = _prepare(request)
    try:
        return json.loads(json.dumps(answer(), default=str))  # neo4j dates become text
    except Exception as exc:
        logger.error("answering failed", exc_info=exc)
        status, message = explain(exc)
        raise HTTPException(status, message) from exc


@app.post("/api/ask/stream", tags=["answers"])
def ask_stream(request: AskRequest) -> StreamingResponse:
    """Same as /api/ask, as JSON lines: `step` events, then one `answer` or `error`."""
    answer = _prepare(request)
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def work() -> None:
        try:
            result = answer(lambda step: events.put({"event": "step", "step": _step_payload(step)}))
            events.put({"event": "answer", "answer": result})
        except Exception as exc:
            logger.error("answering failed", exc_info=exc)
            events.put({"event": "error", "detail": explain(exc)[1]})
        finally:
            events.put(None)

    def lines() -> Iterator[str]:
        while (event := events.get()) is not None:
            yield json.dumps(event, default=str) + "\n"

    threading.Thread(target=work, daemon=True).start()
    return StreamingResponse(lines(), media_type="application/x-ndjson")


# ---------------------------------------------------------------------- graph
@app.get("/api/health", tags=["status"])
def health() -> dict[str, Any]:
    """Is Neo4j reachable, and which model is configured? Makes no Gemini call."""
    settings = backend.settings
    backend.driver.verify_connectivity()
    return {"status": "ok", "model": settings.llm_model, "default_user": settings.memory_user}


@app.get("/api/graph/summary", tags=["graph"])
def graph_summary() -> dict[str, Any]:
    return explore.summary(backend.driver, backend.settings)


@app.get("/api/graph/companies/{name}", tags=["graph"])
def graph_company(name: str) -> dict[str, Any]:
    profile = explore.company_profile(backend.driver, backend.settings, name)
    if profile is None:
        raise HTTPException(404, "This company isn't in the graph.")
    return profile


@app.get("/api/graph/shared-risks", tags=["graph"])
def graph_shared_risks() -> list[dict[str, Any]]:
    return explore.shared_risks(backend.driver, backend.settings)


# --------------------------------------------------------------------- memory
def user_memory(user: UserId) -> MemoryStore:
    return backend.memory(user)


Memory = Annotated[MemoryStore, Depends(user_memory)]


@app.get("/api/users/{user}/memory", tags=["memory"])
def memory_overview(memory: Memory) -> dict[str, Any]:
    return {
        "counts": memory.counts(),
        "long_term": [asdict(m) for m in memory.long_term()],
        "traces": memory.recent_traces(),
    }


@app.delete("/api/users/{user}/memory", tags=["memory"])
def memory_clear(memory: Memory) -> dict[str, int]:
    """Delete everything remembered about this user. The documents are kept."""
    return {"deleted": memory.clear()}


@app.delete("/api/users/{user}/memory/{memory_id}", tags=["memory"])
def memory_forget(memory: Memory, memory_id: str) -> dict[str, int]:
    deleted = memory.forget([memory_id])
    if not deleted:
        raise HTTPException(404, "This memory doesn't exist.")
    return {"deleted": deleted}


@app.get("/api/users/{user}/conversations", tags=["memory"])
def conversations(memory: Memory, limit: Annotated[int, Query(ge=1, le=100)] = 20) -> list[dict[str, Any]]:
    return memory.conversations(limit)


@app.get("/api/users/{user}/conversations/{conversation_id}", tags=["memory"])
def conversation(memory: Memory, conversation_id: str) -> list[dict[str, Any]]:
    if not memory.open_conversation(conversation_id):
        raise HTTPException(404, "This conversation doesn't exist for this user.")
    return memory.messages()


@app.get("/api/users/{user}/traces/{trace_id}", tags=["memory"])
def trace(memory: Memory, trace_id: str) -> dict[str, Any]:
    """How an answer was produced, with the passages it used."""
    found = memory.trace(trace_id)
    if found is None:
        raise HTTPException(404, "This reasoning trace doesn't exist.")
    return {**found, "passages": memory.trace_passages(trace_id)}


@app.put("/api/users/{user}/traces/{trace_id}/feedback", tags=["memory"])
def feedback(memory: Memory, trace_id: str, request: FeedbackRequest) -> dict[str, Any]:
    if not memory.set_feedback(trace_id, request.feedback):
        raise HTTPException(404, "This reasoning trace doesn't exist.")
    return {"feedback": request.feedback}
