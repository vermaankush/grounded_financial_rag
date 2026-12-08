"""
FinancialKnowledgeBase - the single object that ties corpus storage to retrieval.

It is the seam every consumer sits behind (agent, CLI, MCP server), so none of
them has to know how chunks are loaded, how embeddings are wired, or when the
retriever must be rebuilt. Load it once, call `retrieve(...)` for grounded
answers, and `add_company(...)` to ingest a new ticker on the fly.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Optional, Set

from .ingestion.pipeline import DEFAULT_DATA_DIR, ingest_company_symbol, load_chunks
from .models import Chunk, FinancialFact
from .retrieval.embeddings import DEFAULT_EMBED_MODEL
from .retrieval.facts import FACTS_FILENAME, FinancialFactStore
from .retrieval.index import FinancialRetriever
from .retrieval.reranker import Reranker

# Derived embedding matrix, cached next to the corpus (gitignored, re-buildable).
EMBED_CACHE_FILENAME = ".embeddings.npz"

# Report sections worth prioritising when a query is answerable from several
# places. Passed to the retriever as a soft (×1.25) boost, never a hard filter.
DEFAULT_BOOST_SECTIONS: Set[str] = {
    "Management Discussion and Analysis",
    "Financial Highlights",
    "Consolidated Financial Statements",
    "Standalone Financial Statements",
}

# Type alias: a function that turns a batch of texts into a batch of vectors.
EmbedFn = Callable[[list[str]], list[list[float]]]


class FinancialKnowledgeBase:
    """Owns the corpus (`chunks.jsonl`) and a ready-to-query retriever."""

    def __init__(
        self,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        embed_fn: Optional[EmbedFn] = None,
        reranker: Optional[Reranker] = None,
        candidate_k: int = 20,
        embed_cache: bool = True,
        embed_model_id: str = DEFAULT_EMBED_MODEL,
        vector_store=None,
        chunks_from_store: bool = False,
    ):
        """Wire up the corpus location and retrieval options, then load everything.

        Settings here choose the dense-search backend (in-memory numpy vs. a
        `vector_store` Postgres store), whether a reranker (cross-encoder re-scorer)
        runs, and how big the first-stage candidate pool is. `reload()` at the end
        reads the chunks and builds the retriever so the object is query-ready."""
        self.data_dir = Path(data_dir)
        self.embed_fn = embed_fn
        self.reranker = reranker
        # Optional pgvector backend for dense search; None = in-memory numpy matrix.
        self.vector_store = vector_store
        # When True, load chunks from the vector store (Postgres as source of truth),
        # falling back to chunks.jsonl if the store is empty/unavailable.
        self.chunks_from_store = chunks_from_store
        # Persist/reuse the embedding matrix so startup + ingest don't re-embed the
        # whole corpus when nothing changed. Pass embed_cache=False to disable.
        self.embed_cache = embed_cache
        self.embed_model_id = embed_model_id
        # Size of the first-stage candidate pool handed to the reranker. Larger =
        # better recall into the reranker, at more cross-encoder work per query.
        self.candidate_k = candidate_k
        # Per-turn tracking, reset via begin_turn(): how long retrieval took, and the
        # deduped source refs ({filename, url, page}) behind this turn's answer - so a
        # UI/CLI can list sources separately from the (citation-free) answer text.
        self.retrieval_seconds = 0.0
        self.last_sources: list[dict] = []
        self.chunks: list[Chunk] = []
        self.retriever: Optional[FinancialRetriever] = None
        # Structured numeric facts for exact-figure lookups and comparisons.
        self.facts: FinancialFactStore = FinancialFactStore([])
        self.reload()

    def _load_chunks(self) -> list[Chunk]:
        """Load chunks from Postgres when it's the source of truth, else from the file."""
        if self.chunks_from_store and self.vector_store is not None:
            try:
                chunks = self.vector_store.load_chunks()
                if chunks:
                    return chunks
            except Exception:
                pass  # store unavailable/empty -> fall back to the file export
        if (self.data_dir / "chunks.jsonl").exists():
            return load_chunks(self.data_dir)
        return []

    def begin_turn(self) -> None:
        """Reset per-turn tracking (retrieval timer + collected sources)."""
        self.retrieval_seconds = 0.0
        self.last_sources = []

    def _record_sources(self, results: list[tuple[float, Chunk]]) -> None:
        """Add deduped {filename, url, page} refs for this turn's retrieved chunks."""
        seen = {(s["url"], s["page"]) for s in self.last_sources}
        for _, chunk in results:
            m = chunk.metadata
            url = m.get("source_url") or ""
            page = m.get("page")
            if (url, page) in seen:
                continue
            seen.add((url, page))
            filename = url.split("#")[0].rsplit("/", 1)[-1] or (m.get("symbol") or "source")
            self.last_sources.append({"filename": filename, "url": url, "page": page})

    # ----------------------------------------------------------------- state --
    def reload(self) -> None:
        """(Re)load chunks (Postgres or file) and rebuild the retriever index."""
        self.chunks = self._load_chunks()
        cache_path = (self.data_dir / EMBED_CACHE_FILENAME) if (self.embed_cache and self.embed_fn) else None
        self.retriever = FinancialRetriever(
            self.chunks,
            embed_fn=self.embed_fn,
            embed_cache_path=cache_path,
            embed_model_id=self.embed_model_id,
            vector_store=self.vector_store,
        )
        self.facts = self._load_facts()

    def _load_facts(self) -> FinancialFactStore:
        """Load structured numeric facts: the saved `facts.jsonl` if present, else
        derive them straight from the loaded chunks (so it always works offline)."""
        facts_path = self.data_dir / FACTS_FILENAME
        store = FinancialFactStore.from_jsonl(facts_path)
        if store.is_empty and self.chunks:
            store = FinancialFactStore.from_chunks(self.chunks)
        return store

    @property
    def size(self) -> int:
        """Number of chunks currently loaded in the corpus."""
        return len(self.chunks)

    @property
    def is_empty(self) -> bool:
        """True when there are no chunks to search (nothing has been ingested yet)."""
        return not self.chunks

    def companies(self) -> list[str]:
        """Distinct ticker symbols currently in the corpus."""
        return sorted({c.metadata.get("symbol") for c in self.chunks if c.metadata.get("symbol")})

    # -------------------------------------------------------------- ingestion --
    def add_company(self, symbol: str, max_reports: int = 1, max_filings: int = 4) -> int:
        """
        Fetch + ingest one ticker from NSE, append new chunks, and refresh the
        index. Returns the number of *new* chunks added (0 if nothing new).
        """
        new_chunks = ingest_company_symbol(
            symbol=symbol.strip().upper(),
            out_dir=self.data_dir,
            max_reports=max_reports,
            max_filings=max_filings,
        )
        if new_chunks:
            self.reload()  # pull in the freshly appended chunks + rebuild index
        return len(new_chunks)

    # -------------------------------------------------------------- retrieval --
    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        filters: Optional[dict[str, Any]] = None,
        boost_sections: Optional[Set[str]] = DEFAULT_BOOST_SECTIONS,
    ) -> list[tuple[float, Chunk]]:
        """
        Return up to `top_k` (score, Chunk) pairs, most relevant first.

        Two-stage when a reranker is configured: hybrid retrieval fetches a wider
        `candidate_k` pool, then the cross-encoder reorders it and keeps the best
        `top_k`. Without a reranker, this is plain hybrid retrieval.
        """
        if self.is_empty or self.retriever is None:
            return []

        start = time.perf_counter()
        pool = self.candidate_k if self.reranker else top_k
        candidates = self.retriever.retrieve(
            query=query,
            top_k=pool,
            filters=filters,
            boost_sections=boost_sections,
        )
        if self.reranker and candidates:
            results = self.reranker.rerank(query, candidates, top_k=top_k)
        else:
            results = candidates[:top_k]
        self.retrieval_seconds += time.perf_counter() - start
        self._record_sources(results)
        return results

    # ------------------------------------------------------------ numeric --
    def _record_fact_sources(self, facts: list[FinancialFact]) -> None:
        """Add deduped {filename, url, page} refs for a set of looked-up facts."""
        seen = {(s["url"], s["page"]) for s in self.last_sources}
        for f in facts:
            url = f.source_url or ""
            if (url, None) in seen:
                continue
            seen.add((url, None))
            filename = url.split("#")[0].rsplit("/", 1)[-1] or (f.symbol or "source")
            self.last_sources.append({"filename": filename, "url": url, "page": None})

    def lookup_metric(
        self,
        metric: Optional[str] = None,
        symbols: Optional[list[str]] = None,
        period: Optional[str] = None,
        latest_only: bool = False,
    ) -> list[FinancialFact]:
        """Exact numeric lookup over the structured fact store (records sources)."""
        facts = self.facts.lookup(metric=metric, symbols=symbols, period=period, latest_only=latest_only)
        self._record_fact_sources(facts)
        return facts

    def compare_metric(
        self,
        metric: str,
        symbols: list[str],
        period: Optional[str] = None,
    ) -> list[FinancialFact]:
        """One figure per company for a metric, for like-for-like comparison."""
        facts = self.facts.compare(metric=metric, symbols=symbols, period=period)
        self._record_fact_sources(facts)
        return facts
