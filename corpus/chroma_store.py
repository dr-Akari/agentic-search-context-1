"""
ChromaDB-backed document store with hybrid BM25+dense search via RRF.
All public methods are async; sync ChromaDB calls run in asyncio.to_thread().
"""
import re
import asyncio
from dataclasses import dataclass, field

import chromadb
from rank_bm25 import BM25Okapi

from config import settings


@dataclass
class ChunkResult:
    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    text: str
    score: float = 1.0


@dataclass
class DocumentResult:
    document_id: str
    title: str
    chunks: list[ChunkResult] = field(default_factory=list)


class ChromaStore:
    def __init__(self) -> None:
        self._client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
        )
        self._collection_name = settings.chroma_collection
        # BM25 index is built lazily on first keyword search
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._bm25_docs: list[str] = []

    # ------------------------------------------------------------------ #
    # Internal helpers (sync, called via asyncio.to_thread)               #
    # ------------------------------------------------------------------ #

    def _collection(self):
        return self._client.get_or_create_collection(self._collection_name)

    def _build_bm25(self) -> None:
        col = self._collection()
        result = col.get(include=["documents", "ids", "metadatas"])
        self._bm25_ids = result["ids"]
        self._bm25_docs = result["documents"]
        tokenized = [d.lower().split() for d in self._bm25_docs]
        self._bm25 = BM25Okapi(tokenized)

    def _search_sync(
        self,
        query: str,
        n_results: int,
        exclude_ids: list[str],
    ) -> list[ChunkResult]:
        col = self._collection()
        total = col.count()
        if total == 0:
            return []

        # ---- Dense (embedding) search ----
        n_dense = min(n_results, total)
        dense = col.query(
            query_texts=[query],
            n_results=n_dense,
            include=["documents", "metadatas", "distances"],
        )
        dense_ids: list[str] = dense["ids"][0]
        dense_docs: list[str] = dense["documents"][0]
        dense_metas: list[dict] = dense["metadatas"][0]

        # ---- Sparse (BM25) search ----
        if self._bm25 is None:
            self._build_bm25()
        query_tokens = query.lower().split()
        bm25_scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            zip(self._bm25_ids, self._bm25_docs, bm25_scores),
            key=lambda x: -x[2],
        )[:n_results]

        # ---- Reciprocal Rank Fusion ----
        K = 60
        rrf: dict[str, float] = {}
        for rank, id_ in enumerate(dense_ids):
            rrf[id_] = rrf.get(id_, 0.0) + 1.0 / (K + rank + 1)
        for rank, (id_, _, _) in enumerate(ranked):
            rrf[id_] = rrf.get(id_, 0.0) + 1.0 / (K + rank + 1)

        # Build id→(doc, meta) lookup
        lookup: dict[str, tuple[str, dict]] = {}
        for id_, doc, meta in zip(dense_ids, dense_docs, dense_metas):
            lookup[id_] = (doc, meta)
        for id_, doc, _ in ranked:
            if id_ not in lookup:
                # Fetch metadata for BM25-only hits
                r = col.get(ids=[id_], include=["documents", "metadatas"])
                if r["ids"]:
                    lookup[id_] = (r["documents"][0], r["metadatas"][0])

        exclude_set = set(exclude_ids)
        results: list[ChunkResult] = []
        for id_ in sorted(rrf, key=lambda x: -rrf[x]):
            if id_ in exclude_set:
                continue
            if id_ not in lookup:
                continue
            doc, meta = lookup[id_]
            results.append(
                ChunkResult(
                    chunk_id=id_,
                    document_id=meta.get("document_id", id_),
                    document_title=meta.get("title", ""),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=doc,
                    score=rrf[id_],
                )
            )
            if len(results) >= n_results:
                break

        return results

    def _grep_sync(self, pattern: str, exclude_ids: list[str]) -> list[ChunkResult]:
        col = self._collection()
        # Extract a literal prefix for pre-filter; fall back to full scan
        literal = re.split(r"[.+*?^${}()\[\]|\\]", pattern)[0][:40]
        if literal:
            raw = col.get(
                where_document={"$contains": literal},
                include=["documents", "metadatas", "ids"],
            )
        else:
            raw = col.get(include=["documents", "metadatas", "ids"])

        compiled = re.compile(pattern, re.IGNORECASE)
        exclude_set = set(exclude_ids)
        results: list[ChunkResult] = []
        for id_, doc, meta in zip(raw["ids"], raw["documents"], raw["metadatas"]):
            if id_ in exclude_set:
                continue
            if compiled.search(doc):
                results.append(
                    ChunkResult(
                        chunk_id=id_,
                        document_id=meta.get("document_id", id_),
                        document_title=meta.get("title", ""),
                        chunk_index=int(meta.get("chunk_index", 0)),
                        text=doc,
                        score=1.0,
                    )
                )
                if len(results) >= 5:
                    break
        return results

    def _read_document_sync(self, document_id: str) -> DocumentResult | None:
        col = self._collection()
        raw = col.get(
            where={"document_id": document_id},
            include=["documents", "metadatas", "ids"],
        )
        if not raw["ids"]:
            return None
        chunks = []
        for id_, doc, meta in zip(raw["ids"], raw["documents"], raw["metadatas"]):
            chunks.append(
                ChunkResult(
                    chunk_id=id_,
                    document_id=document_id,
                    document_title=meta.get("title", ""),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=doc,
                    score=1.0,
                )
            )
        chunks.sort(key=lambda c: c.chunk_index)
        title = chunks[0].document_title if chunks else document_id
        return DocumentResult(document_id=document_id, title=title, chunks=chunks)

    # ------------------------------------------------------------------ #
    # Public async API                                                     #
    # ------------------------------------------------------------------ #

    async def search(
        self,
        query: str,
        n_results: int = 50,
        exclude_ids: list[str] | None = None,
    ) -> list[ChunkResult]:
        return await asyncio.to_thread(
            self._search_sync, query, n_results, exclude_ids or []
        )

    async def grep(
        self,
        pattern: str,
        exclude_ids: list[str] | None = None,
    ) -> list[ChunkResult]:
        return await asyncio.to_thread(self._grep_sync, pattern, exclude_ids or [])

    async def read_document(self, document_id: str) -> DocumentResult | None:
        return await asyncio.to_thread(self._read_document_sync, document_id)

    def invalidate_bm25_cache(self) -> None:
        """Call after ingesting new documents."""
        self._bm25 = None
        self._bm25_ids = []
        self._bm25_docs = []
