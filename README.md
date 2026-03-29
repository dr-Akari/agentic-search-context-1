# Context-1 Agent Harness

A full agent harness for [Chroma's Context-1](https://huggingface.co/chromadb/context-1) — a 20B open-weights retrieval model that decomposes queries, searches a document corpus iteratively, and self-edits its context window.

This harness implements the observe-reason-act loop described in the [Context-1 white paper](https://www.trychroma.com/research/context-1), serves it via a FastAPI SSE backend, and exposes a real-time browser UI that shows every reasoning step, tool call, and token budget transition as they happen.

---

## How it works

```
User / Manager LLM
       │
       ▼
  Agent Harness  ──────────────────────────────────┐
  (observe-reason-act loop)                        │
       │                                           │
       ├── search_corpus()  BM25 + dense + RRF     │
       ├── grep_corpus()    regex matching          ├── ChromaDB
       ├── read_document()  full doc retrieval      │
       └── prune_chunks()   context management      │
                                                   │
  Token budget: 32 768 tokens                      │
  · Unrestricted  < 24 576 (75%)                   │
  · Soft          24 576–28 672 (75–87.5%)          │
  · Hard          > 28 672 (87.5%)                 │
                                                   │
  vLLM serving chromadb/context-1 ─────────────────┘
```

**Direct mode** — your question goes straight to the retrieval agent.
**Manager LLM mode** — a second LLM decomposes your question into sub-queries, runs each through the retrieval agent, then synthesises a final answer.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11+ | 3.12 or 3.13 work fine |
| GPU with ≥ 40 GB VRAM | Context-1 is 20B (BF16). Two A100 40 GB or one A100 80 GB / H100. |
| [vLLM](https://docs.vllm.ai) | Serves Context-1 at an OpenAI-compatible endpoint |
| [ChromaDB](https://docs.trychroma.com) | HTTP server mode; holds your document corpus |

---

## 1 — Clone and create the virtual environment

```bash
git clone <your-repo-url> context-1-pilot
cd context-1-pilot

python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

> All subsequent commands assume the venv is **active** (or you prefix them with `.venv/Scripts/python` / `.venv/bin/python`).

---

## 2 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs FastAPI, uvicorn, the OpenAI Python client, ChromaDB client, tiktoken, rank-bm25, and pydantic-settings — all scoped to the project venv.

---

## 3 — Start ChromaDB

ChromaDB must run in HTTP server mode so the harness can reach it.

```bash
pip install chromadb          # if not already on your server image
chroma run --host 0.0.0.0 --port 8000 --path ./chroma-data
```

Leave this running. The `--path` directory is where ChromaDB persists data.

---

## 4 — Ingest your documents into ChromaDB

Documents need three metadata fields for the harness to work correctly:

| Field | Type | Description |
|---|---|---|
| `document_id` | string | Groups all chunks that belong to the same source document |
| `title` | string | Human-readable document title (shown in the UI) |
| `chunk_index` | int | Chunk order within its document (0-based) |

**Minimal ingestion example:**

```python
import chromadb
from chromadb.utils import embedding_functions

client = chromadb.HttpClient(host="localhost", port=8000)
col = client.get_or_create_collection(
    name="documents",
    embedding_function=embedding_functions.DefaultEmbeddingFunction(),
)

# One call per chunk
col.add(
    ids=["doc1_chunk0", "doc1_chunk1", "doc1_chunk2"],
    documents=[
        "First 500 words of the document...",
        "Next 500 words...",
        "Final section...",
    ],
    metadatas=[
        {"document_id": "doc1", "title": "Annual Report 2024", "chunk_index": 0},
        {"document_id": "doc1", "title": "Annual Report 2024", "chunk_index": 1},
        {"document_id": "doc1", "title": "Annual Report 2024", "chunk_index": 2},
    ],
)
```

Run this script with the project venv active. Repeat for each document you want to make searchable.

**Chunk size guidance:** 300–600 tokens per chunk works well. Larger chunks give more context per result; smaller chunks improve search precision.

---

## 5 — Download and serve Context-1 with vLLM

Context-1 is hosted at [huggingface.co/chromadb/context-1](https://huggingface.co/chromadb/context-1). You need to be logged in to Hugging Face to download it.

```bash
# On your GPU server (not the venv — system or separate venv for vLLM)
pip install vllm huggingface_hub

huggingface-cli login    # enter your HF token

vllm serve chromadb/context-1 \
  --host 0.0.0.0 \
  --port 8001 \
  --served-model-name context-1 \
  --tensor-parallel-size 2 \   # set to match your GPU count
  --dtype bfloat16 \
  --max-model-len 32768
```

Wait for the log line `Application startup complete` before proceeding. The model will be available at `http://<your-host>:8001/v1`.

> **Tip:** If you have a single 80 GB GPU, drop `--tensor-parallel-size 2`. For four 40 GB GPUs use `--tensor-parallel-size 4`.

---

## 6 — (Optional) Start a Manager LLM

Manager LLM mode requires a second OpenAI-compatible endpoint. This can be another vLLM instance, OpenAI's API, or any compatible server.

```bash
# Example: serve a smaller model for orchestration on a separate port
vllm serve meta-llama/Llama-3-8B-Instruct \
  --host 0.0.0.0 \
  --port 8002 \
  --served-model-name llama-3-8b
```

Or point it at OpenAI directly by setting `MANAGER_BASE_URL=https://api.openai.com/v1` and providing your key.

---

## 7 — Configure the harness

```bash
cp .env.example .env
```

Edit `.env` to match your setup:

```env
# vLLM endpoint for Context-1
CONTEXT1_BASE_URL=http://<gpu-host>:8001/v1
CONTEXT1_API_KEY=none               # vLLM default; set if you added --api-key
CONTEXT1_MODEL=context-1            # must match --served-model-name in vLLM

# Manager LLM (skip if only using Direct mode)
MANAGER_BASE_URL=http://<gpu-host>:8002/v1
MANAGER_API_KEY=none
MANAGER_MODEL=llama-3-8b

# ChromaDB
CHROMA_HOST=<chroma-host>
CHROMA_PORT=8000
CHROMA_COLLECTION=documents         # collection name you used when ingesting

# Optional tuning
MAX_TRAJECTORY_LENGTH=20            # max agent turns before forced stop
SERVER_PORT=7860
```

---

## 8 — Start the harness

```bash
# From the project root, with venv active
python run.py
```

Expected output:

```
Starting Context-1 Agent Harness on http://0.0.0.0:7860
  Context-1 model : context-1 @ http://<gpu-host>:8001/v1
  ChromaDB        : <chroma-host>:8000/documents
  Manager LLM     : llama-3-8b @ http://<gpu-host>:8002/v1
INFO:     Application startup complete.
```

Open **http://localhost:7860** (or the host's IP from JupyterLab) in a browser.

---

## 9 — Using the UI

```
┌─────────────────────────────────────────────────────┐
│  Context-1 Agent Harness    [Direct] [Manager LLM]  │
├─────────────────────────────────────────────────────┤
│  [Your question here...               ] [Run][Clear] │
├──────────────────────────┬──────────────────────────┤
│  Agent Trace             │  Detail Pane             │
│                          │                          │
│  Turn 1                  │  Click any tool call     │
│    🧠 Reasoning…         │  to see full args and    │
│    🔍 search_corpus(…)   │  result text here.       │
│    🔎 grep_corpus(…)     │                          │
│    [Token bar ████ 42%]  │                          │
│                          │                          │
│  ✅ Final Answer          │                          │
│    1. doc-123 — "…"      │                          │
└──────────────────────────┴──────────────────────────┘
│  unrestricted  Turn 3  8,192 / 32 768 tokens  4.2s  │
└─────────────────────────────────────────────────────┘
```

**Direct mode** — the retrieval agent answers your question directly. Best for targeted document lookups.

**Manager LLM mode** — a second LLM first breaks your question into sub-queries, runs each through the retrieval agent, then writes a synthesised answer with citations. Best for complex, multi-faceted questions.

**Token budget bar** changes colour as the agent works:
- Green — unrestricted, searching freely
- Yellow — soft threshold, results truncated, agent pruning
- Red — hard cutoff, agent must conclude immediately

**Click any tool card** in the trace to see the full arguments and raw result text in the detail pane on the right.

---

## Health check

```bash
curl http://localhost:7860/health
```

```json
{
  "status": "ok",
  "chroma": "ok",
  "context1_url": "http://<gpu-host>:8001/v1",
  "model": "context-1",
  "collection": "documents"
}
```

If `chroma` shows `"unreachable"`, verify ChromaDB is running and `CHROMA_HOST`/`CHROMA_PORT` are correct.

---

## Project layout

```
context-1-pilot/
├── agent/
│   ├── context_manager.py   # token budget, phase transitions, deduplication
│   ├── events.py            # all SSE event dataclasses
│   ├── harness.py           # observe-reason-act loop (async generator)
│   └── tools.py             # tool schemas + executor
├── corpus/
│   └── chroma_store.py      # hybrid BM25+dense search, grep, read_document
├── manager/
│   └── orchestrator.py      # plan → retrieve → synthesise
├── server/
│   └── app.py               # FastAPI: POST /run, GET /stream/{id}, GET /
├── ui/
│   └── index.html           # self-contained SPA, no build step
├── config.py                # pydantic-settings config (reads .env)
├── requirements.txt
├── .env.example
└── run.py                   # entry point
```

---

## Reference

- [Context-1 white paper](https://www.trychroma.com/research/context-1)
- [chromadb/context-1 on Hugging Face](https://huggingface.co/chromadb/context-1)
- [vLLM documentation](https://docs.vllm.ai)
- [ChromaDB documentation](https://docs.trychroma.com)
