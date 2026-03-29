"""
Tool schemas (passed to vLLM) and the executor that dispatches calls to ChromaStore.
"""
from __future__ import annotations

from corpus.chroma_store import ChromaStore, ChunkResult, DocumentResult
from agent.context_manager import ContextManager

# ------------------------------------------------------------------ #
# OpenAI-format tool schemas                                          #
# ------------------------------------------------------------------ #

ALL_TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_corpus",
            "description": (
                "Hybrid BM25+dense retrieval over the document corpus with RRF fusion. "
                "Returns up to 50 ranked chunks. Use parallel calls with different query "
                "angles for comprehensive coverage. Previously seen chunks are auto-excluded."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language search query.",
                    },
                    "n_results": {
                        "type": "integer",
                        "description": "Number of results to return (default 10, max 50).",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_corpus",
            "description": (
                "Regex/substring search across the corpus. Returns up to 5 matching chunks. "
                "Best for exact terms, identifiers, codes, dates, or specific phrases."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Python regex pattern (case-insensitive).",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": (
                "Retrieve the full text of a document by its ID. Use when a search result "
                "chunk suggests the full document contains more relevant information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "The document_id from a previous search or grep result.",
                    },
                },
                "required": ["document_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prune_chunks",
            "description": (
                "Remove chunks from your active context to free token budget. "
                "Use proactively when chunks are no longer needed. "
                "Required when approaching the hard token cutoff."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chunk_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of chunk_ids to remove from context.",
                    },
                },
                "required": ["chunk_ids"],
            },
        },
    },
]

TOOL_SCHEMA_MAP: dict[str, dict] = {
    s["function"]["name"]: s for s in ALL_TOOL_SCHEMAS
}


def get_active_schemas(available: list[str]) -> list[dict]:
    return [TOOL_SCHEMA_MAP[name] for name in available if name in TOOL_SCHEMA_MAP]


# ------------------------------------------------------------------ #
# Result formatters                                                    #
# ------------------------------------------------------------------ #

def _fmt_chunks(chunks: list[ChunkResult], header: str) -> str:
    if not chunks:
        return f"{header}\n(no results)"
    lines = [header]
    for c in chunks:
        lines.append(
            f"\n[chunk_id={c.chunk_id}] document_id={c.document_id} | "
            f"title=\"{c.document_title}\" | chunk={c.chunk_index}"
        )
        lines.append(c.text)
        lines.append("---")
    return "\n".join(lines)


def _fmt_document(doc: DocumentResult) -> str:
    lines = [
        f"[document_id={doc.document_id}] title=\"{doc.title}\" "
        f"({len(doc.chunks)} chunks)"
    ]
    for c in doc.chunks:
        lines.append(f"\n[chunk_id={c.chunk_id}] chunk={c.chunk_index}")
        lines.append(c.text)
        lines.append("---")
    return "\n".join(lines)


# ------------------------------------------------------------------ #
# Executor                                                            #
# ------------------------------------------------------------------ #

class ToolExecutor:
    def __init__(self, store: ChromaStore, ctx: ContextManager) -> None:
        self._store = store
        self._ctx = ctx

    async def execute(self, tool_name: str, args: dict) -> str:
        """Dispatch to the correct tool, apply budget truncation, update context manager."""
        if tool_name == "search_corpus":
            result = await self._search_corpus(args)
        elif tool_name == "grep_corpus":
            result = await self._grep_corpus(args)
        elif tool_name == "read_document":
            result = await self._read_document(args)
        elif tool_name == "prune_chunks":
            result = self._prune_chunks(args)
        else:
            result = f"[Unknown tool: {tool_name}]"

        # Apply per-phase token budget cap
        budget = self._ctx.result_token_budget(tool_name)
        result, _ = self._ctx.truncate_result(result, budget)
        return result

    async def _search_corpus(self, args: dict) -> str:
        query = args.get("query", "")
        n = min(int(args.get("n_results", 10)), 50)
        chunks = await self._store.search(
            query=query,
            n_results=n,
            exclude_ids=self._ctx.excluded_ids,
        )
        self._ctx.mark_seen([c.chunk_id for c in chunks])
        header = f"search_corpus({query!r}) → {len(chunks)} result(s)"
        return _fmt_chunks(chunks, header)

    async def _grep_corpus(self, args: dict) -> str:
        pattern = args.get("pattern", "")
        chunks = await self._store.grep(
            pattern=pattern,
            exclude_ids=self._ctx.excluded_ids,
        )
        self._ctx.mark_seen([c.chunk_id for c in chunks])
        header = f"grep_corpus({pattern!r}) → {len(chunks)} match(es)"
        return _fmt_chunks(chunks, header)

    async def _read_document(self, args: dict) -> str:
        doc_id = args.get("document_id", "")
        doc = await self._store.read_document(doc_id)
        if doc is None:
            return f"[read_document: no document found with id={doc_id!r}]"
        self._ctx.mark_seen([c.chunk_id for c in doc.chunks])
        return _fmt_document(doc)

    def _prune_chunks(self, args: dict) -> str:
        chunk_ids: list[str] = args.get("chunk_ids", [])
        self._ctx.mark_pruned(chunk_ids)
        if not chunk_ids:
            return "[prune_chunks: no chunk_ids provided]"
        return (
            f"[prune_chunks: removed {len(chunk_ids)} chunk(s) from context: "
            + ", ".join(chunk_ids)
            + "]"
        )
