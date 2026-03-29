# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All commands use the **project-local `.venv`** — never the global Python installation.

```bash
# Install / sync dependencies
.venv/Scripts/pip install -r requirements.txt

# Run the server
.venv/Scripts/python run.py

# Quick import check
.venv/Scripts/python -c "import fastapi, openai, chromadb, tiktoken, rank_bm25; print('ok')"
```

The server starts at `http://0.0.0.0:7860` by default (configurable via `SERVER_PORT` in `.env`).

## Configuration

Copy `.env.example` to `.env` and fill in your values:

| Variable | Purpose |
|---|---|
| `CONTEXT1_BASE_URL` | vLLM endpoint serving `chromadb/context-1` (`/v1` path) |
| `CONTEXT1_MODEL` | Model name as registered in vLLM |
| `CHROMA_HOST/PORT/COLLECTION` | ChromaDB HTTP server |
| `MANAGER_BASE_URL/MODEL` | Any OpenAI-compatible LLM for manager mode |

## Architecture

```
run.py                  → uvicorn entry point
server/app.py           → FastAPI: POST /run (creates session), GET /stream/{id} (SSE)
agent/
  harness.py            → Core observe-reason-act loop (async generator of AgentEvents)
  context_manager.py    → Token budget tracking, phase transitions, chunk deduplication
  tools.py              → Tool schemas + ToolExecutor (dispatches to ChromaStore)
  events.py             → All SSE event dataclasses
corpus/chroma_store.py  → Hybrid BM25+dense search, grep, read_document (async wrappers over ChromaDB)
manager/orchestrator.py → Manager LLM: plan → N×retrieve → synthesise
ui/index.html           → Self-contained SPA (no build step); consumes SSE stream
config.py               → pydantic-settings Settings singleton
```

### Agent loop (harness.py)

Implements the Context-1 white paper observe-reason-act cycle:
1. Stream vLLM response, accumulating reasoning text and tool call deltas separately
2. Execute all tool calls in parallel (`asyncio.gather`)
3. Append tool results + token-budget footer to message history
4. Repeat until model produces text-only output (final answer) or max turns reached

Token budget phases (32 768-token context window):
- **Unrestricted** < 24 576 tokens: all tools available
- **Soft** 24 576–28 672: results truncated, pruning suggestions emitted
- **Hard** > 28 672: only `prune_chunks` or final answer allowed

### SSE protocol

`POST /run` → `{session_id}`. Then `GET /stream/{session_id}` returns `text/event-stream`.
Each `data:` line is a JSON object with an `event_type` field. See `agent/events.py` for all types.

### ChromaDB corpus setup

Documents must be ingested into ChromaDB with metadata fields:
- `document_id` (string) — groups chunks belonging to the same document
- `title` (string) — human-readable document title
- `chunk_index` (int) — ordering within document

BM25 index is built lazily on first keyword search and cached in memory. Call
`store.invalidate_bm25_cache()` after ingesting new documents.
