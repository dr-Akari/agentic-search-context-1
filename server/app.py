"""
FastAPI server with SSE streaming.

POST /run          → create session, start background agent task
GET  /stream/{id}  → drain SSE event queue for session
GET  /health       → liveness probe
GET  /             → serve UI
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import uuid
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from config import settings
from corpus.chroma_store import ChromaStore
from agent.harness import AgentHarness
from agent.events import StreamEndEvent
from manager.orchestrator import ManagerOrchestrator

# ------------------------------------------------------------------ #
# App setup                                                           #
# ------------------------------------------------------------------ #

app = FastAPI(title="Context-1 Agent Harness", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_store = ChromaStore()
_harness = AgentHarness(_store)
_orchestrator = ManagerOrchestrator(_store)

# session_id → asyncio.Queue of serialised SSE data strings
_sessions: dict[str, asyncio.Queue[str]] = {}

UI_DIR = Path(__file__).parent.parent / "ui"

# ------------------------------------------------------------------ #
# Request / response models                                           #
# ------------------------------------------------------------------ #

class RunRequest(BaseModel):
    query: str
    mode: str = "direct"  # "direct" | "manager"


class RunResponse(BaseModel):
    session_id: str


# ------------------------------------------------------------------ #
# Background task                                                     #
# ------------------------------------------------------------------ #

async def _agent_to_queue(
    session_id: str,
    request: RunRequest,
    queue: asyncio.Queue[str],
) -> None:
    def _put(event) -> None:
        data = json.dumps(dataclasses.asdict(event))
        try:
            queue.put_nowait(data)
        except asyncio.QueueFull:
            pass  # client disconnected; queue is full

    try:
        if request.mode == "manager":
            gen = _orchestrator.run(request.query)
        else:
            gen = _harness.run(request.query)

        async for event in gen:
            _put(event)

    except Exception as exc:
        from agent.events import ErrorEvent
        _put(ErrorEvent(message=str(exc), turn=0))
    finally:
        end = StreamEndEvent(session_id=session_id)
        _put(json.dumps(dataclasses.asdict(end)))  # already a string after _put wrapper
        # Put a sentinel so the SSE generator knows to close
        try:
            queue.put_nowait("__END__")
        except asyncio.QueueFull:
            pass


# ------------------------------------------------------------------ #
# Endpoints                                                           #
# ------------------------------------------------------------------ #

@app.post("/run", response_model=RunResponse)
async def create_run(request: RunRequest) -> RunResponse:
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")
    session_id = str(uuid.uuid4())
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=2000)
    _sessions[session_id] = queue
    asyncio.create_task(_agent_to_queue(session_id, request, queue))
    return RunResponse(session_id=session_id)


@app.get("/stream/{session_id}")
async def stream_run(session_id: str) -> StreamingResponse:
    queue = _sessions.get(session_id)
    if queue is None:
        raise HTTPException(status_code=404, detail="Session not found")

    async def _generate() -> AsyncGenerator[str, None]:
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=60.0)
                except asyncio.TimeoutError:
                    yield "data: {\"event_type\": \"keepalive\"}\n\n"
                    continue

                if item == "__END__":
                    break
                yield f"data: {item}\n\n"
        finally:
            _sessions.pop(session_id, None)

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/health")
async def health() -> dict:
    chroma_ok = True
    try:
        _store._client.heartbeat()
    except Exception:
        chroma_ok = False
    return {
        "status": "ok",
        "chroma": "ok" if chroma_ok else "unreachable",
        "context1_url": settings.context1_base_url,
        "model": settings.context1_model,
        "collection": settings.chroma_collection,
    }


@app.get("/")
async def root() -> HTMLResponse:
    index = UI_DIR / "index.html"
    if not index.exists():
        return HTMLResponse("<h1>UI not found</h1>", status_code=404)
    return HTMLResponse(index.read_text(encoding="utf-8"))
