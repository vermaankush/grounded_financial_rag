"""
In-memory hybrid retriever: find the chunks most relevant to a question.

Two search methods are combined here. BM25 (keyword-overlap scoring) rewards chunks
that share the query's exact words, tuned for financial text (fiscal years, percents,
currency). Dense embeddings (meaning-based vectors) catch chunks that mean the same
thing in different words. Their two rankings are merged with RRF (Reciprocal Rank
Fusion, a vote-by-rank blend) so neither method dominates.
"""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Set, Optional, Dict, Any, Callable

import numpy as np

#local imports
from ..models import Chunk
from .embeddings import embeddings_signature, load_cached_embeddings, save_cached_embeddings
from .query import expand_query, numeric_intent

# A line that looks like a table row: a number (optionally ₹/%/crore) with at least
# one more number or a label:value shape. Used to score how "table-heavy" a chunk is.
_TABLE_ROW = re.compile(
    r"(₹|rs\.?|inr)?\s*-?\(?\d[\d,]*(?:\.\d+)?\)?\s*(%|crore|lakh|per share)?"
    r".*?-?\(?\d[\d,]*(?:\.\d+)?\)?|:\s*₹?\s*-?\d",
    re.I,
)
# How strongly to favour table-dense chunks when the query clearly wants a figure.
NUMERIC_BOOST = 1.3
NUMERIC_DENSITY_THRESHOLD = 0.3


def numeric_density(text: str) -> float:
    """Fraction of a chunk's non-empty lines that look like numeric/table rows.

    1.0 means every line is a figure row (a financial statement); ~0 means prose.
    Used to nudge table-heavy passages up the ranking for "what was X?" questions.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    return sum(1 for ln in lines if _TABLE_ROW.search(ln)) / len(lines)


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    """Scale each row vector to length 1. This lets us compare two vectors with a
    simple dot product and get their cosine similarity (a 0-to-1 'how alike' score)."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


# --------------------------------------------------------------------------- #
# Search (BM25 + optional dense embeddings, fused via Reciprocal Rank Fusion).
# --------------------------------------------------------------------------- #


# Retain numbers, financial units, percentages, and tickers.
STOPWORDS: Set[str] = {
    "a", "an", "the", "of", "and", "or", "in", "on", "for", "to", "by", "with",
    "at", "from", "is", "was", "were", "are", "be", "as", "it", "its", "this",
    "that", "what", "which", "who", "how", "did", "does", "do", "an", "their"
}

# Extracts financial tokens like: 7.6%, $100, 100bps, fy25, 2025-26, cr, inr
FINANCIAL_TOKEN_PATTERN = re.compile(
    r"\b[a-z]{1,10}\d{2,4}\b|"           # fy25, q3fy26
    r"\b\d{4}-\d{2,4}\b|"               # 2025-26
    r"\$?\d+(?:\.\d+)?%?|"              # $100, 7.6%, 3.4
    r"\b[a-z0-9_-]+\b",                  # standard words & terms
    re.IGNORECASE
)


def tokenize_financial(text: str) -> list[str]:
    """Tokenize preserving numbers, percentages, fiscal years, and currency markers."""
    tokens = []
    for match in FINANCIAL_TOKEN_PATTERN.finditer(text.lower()):
        token = match.group(0)
        if token not in STOPWORDS and len(token) > 1:
            tokens.append(token)
    return tokens


def extract_header_and_body(text: str) -> tuple[str, str]:
    """Separates the synthetic metadata header from the actual document body."""
    if text.startswith("[") and "]\n" in text:
        header_end = text.index("]\n")
        return text[1:header_end], text[header_end + 2:]
    return "", text


class BM25Index:
    """
    Field-weighted BM25 index with structured metadata filtering.
    Scores body text and citation headers separately to balance semantic intent.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        k1: float = 1.4,
        b: float = 0.65,
        header_boost: float = 1.5,
    ):
        """Pre-compute everything BM25 needs so each later search is fast: per-chunk
        word counts for body and header, each chunk's length, and every word's IDF
        (inverse document frequency, a rarer-word-counts-more weight)."""
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.header_boost = header_boost

        self.body_tfs: list[Counter[str]] = []
        self.header_tfs: list[Counter[str]] = []
        self.lengths: list[int] = []

        for c in chunks:
            header, body = extract_header_and_body(c.text)
            b_tf = Counter(tokenize_financial(body))
            h_tf = Counter(tokenize_financial(header))
            self.body_tfs.append(b_tf)
            self.header_tfs.append(h_tf)
            self.lengths.append(sum(b_tf.values()) + sum(h_tf.values()))

        self.total_docs = len(chunks)
        self.avgdl = sum(self.lengths) / max(self.total_docs, 1)

        # Document frequencies across corpus
        doc_frequencies: Counter[str] = Counter()
        for b_tf, h_tf in zip(self.body_tfs, self.header_tfs):
            unique_terms = set(b_tf.keys()) | set(h_tf.keys())
            doc_frequencies.update(unique_terms)

        # Robertson-Spärck Jones IDF
        self.idf: dict[str, float] = {
            term: math.log(1 + (self.total_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_frequencies.items()
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> list[tuple[float, Chunk]]:
        """
        Search candidate chunks with BM25 scoring and metadata filtering.

        Args:
            query: User search query.
            top_k: Maximum chunks to return.
            filters: Exact match filter on chunk metadata (e.g., {"symbol": "RELIANCE", "period": "FY 2025-26"}).
        """
        q_tokens = tokenize_financial(query)
        if not q_tokens:
            return []

        scored: list[tuple[float, Chunk]] = []

        for idx, chunk in enumerate(self.chunks):
            # Apply hard metadata filter if specified
            if filters:
                meta = chunk.metadata
                if any(meta.get(k) != v for k, v in filters.items()):
                    continue

            b_tf = self.body_tfs[idx]
            h_tf = self.header_tfs[idx]
            dl = self.lengths[idx]

            score = 0.0
            for t in q_tokens:
                if t not in self.idf:
                    continue

                # Header match weighting + body match
                tf_combined = b_tf.get(t, 0) + (self.header_boost * h_tf.get(t, 0))
                if tf_combined <= 0:
                    continue

                term_idf = self.idf[t]
                term_score = (
                    term_idf
                    * (tf_combined * (self.k1 + 1))
                    / (tf_combined + self.k1 * (1 - self.b + self.b * (dl / self.avgdl)))
                )
                score += term_score

            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]


class FinancialRetriever:
    """
    Advanced Multi-Stage Retriever.
    Combines:
      1. BM25 with financial tokenization and query relaxation.
      2. Optional Dense Embedding vector retrieval.
      3. Reciprocal Rank Fusion (RRF) with metadata boosting (e.g. section priority).
    """

    def __init__(
        self,
        chunks: list[Chunk],
        embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        embed_cache_path: Optional[Path] = None,
        embed_model_id: str = "",
        vector_store=None,
    ):
        """Build the BM25 index and, when an `embed_fn` is given, prepare dense search.
        For the in-memory backend it embeds every chunk into one matrix (reusing a
        cache when it can); with a `vector_store` those vectors already live in
        Postgres, so only the query gets embedded at search time."""
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.embed_fn = embed_fn
        self.vector_store = vector_store
        self._by_id = {c.chunk_id: c for c in chunks}
        self.chunk_embeddings: Optional[np.ndarray] = None
        # Precompute how table-heavy each chunk is, so numeric queries can favour
        # financial-statement rows without re-scanning text on every search.
        self._numeric_density = {
            c.chunk_id: numeric_density(extract_header_and_body(c.text)[1]) for c in chunks
        }

        # Build the in-memory matrix only for the local backend; with a vector store
        # the document vectors live in Postgres (embed_fn still embeds the query).
        if self.embed_fn and chunks and self.vector_store is None:
            self.chunk_embeddings = self._build_embeddings(chunks, embed_cache_path, embed_model_id)

    def _build_embeddings(self, chunks, cache_path, model_id) -> np.ndarray:
        """Load the normalised embedding matrix from cache, or compute and cache it."""
        signature = embeddings_signature(model_id, [c.chunk_id for c in chunks])
        if cache_path is not None:
            cached = load_cached_embeddings(cache_path, signature)
            if cached is not None:
                return cached
        # Embed document bodies, stored as a normalised matrix so a query scores
        # against the whole corpus in one matmul.
        texts = [extract_header_and_body(c.text)[1] for c in chunks]
        matrix = _normalize_rows(np.asarray(self.embed_fn(texts), dtype=np.float32))
        if cache_path is not None:
            save_cached_embeddings(cache_path, signature, matrix)
        return matrix

    def _dense_search(self, query: str, top_k: int) -> list[tuple[float, Chunk]]:
        """Embed the query and return the `top_k` chunks whose vectors are most alike.
        Uses the Postgres ANN (approximate nearest-neighbour, fast close-match search)
        index when a vector store is set, otherwise one matmul over the in-memory
        matrix. Scores are cosine similarity, higher = more relevant."""
        if self.embed_fn is None:
            return []
        q = np.asarray(self.embed_fn([query])[0], dtype=np.float32)
        q /= (np.linalg.norm(q) or 1.0)
        if self.vector_store is not None:
            # pgvector ANN: cosine distance in [0,2] -> similarity so higher = better.
            hits = self.vector_store.search(q, top_k)
            return [(1.0 - dist, self._by_id[cid]) for cid, dist in hits if cid in self._by_id]
        if self.chunk_embeddings is None:
            return []
        sims = self.chunk_embeddings @ q  # cosine similarity (rows are normalised)
        top_idx = np.argsort(-sims)[:top_k]
        return [(float(sims[i]), self.chunks[i]) for i in top_idx]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        rrf_k: int = 60,
        boost_sections: Optional[Set[str]] = None,
    ) -> list[tuple[float, Chunk]]:
        """
        Retrieves the top chunks using Reciprocal Rank Fusion (RRF).
        Fuses lexical BM25 and semantic dense scores, adjusting for section relevance.
        """
        candidate_k = min(len(self.chunks), top_k * 4)

        # 1. Lexical BM25 ranking. Expand financial abbreviations ("PBT" -> "profit
        #    before tax") so keyword search matches the way filings phrase things.
        bm25_ranked = self.bm25.search(expand_query(query), top_k=candidate_k, filters=filters)

        # 2. Dense semantic ranking (if embedding function provided). Embeddings read
        #    the natural question best, so the original query is used here.
        dense_ranked = self._dense_search(query, top_k=candidate_k) if self.embed_fn else []

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[str, float] = defaultdict(float)
        chunk_map: dict[str, Chunk] = {}

        for rank, (_, chunk) in enumerate(bm25_ranked):
            cid = chunk.chunk_id
            chunk_map[cid] = chunk
            rrf_scores[cid] += 1.0 / (rrf_k + rank + 1)

        for rank, (_, chunk) in enumerate(dense_ranked):
            cid = chunk.chunk_id
            chunk_map[cid] = chunk
            rrf_scores[cid] += 1.0 / (rrf_k + rank + 1)

        # Section priority adjustment (e.g. prioritize MDA or Financial Statements)
        if boost_sections:
            for cid, chunk in chunk_map.items():
                if chunk.metadata.get("section") in boost_sections:
                    rrf_scores[cid] *= 1.25

        # Numeric/table awareness: when the question wants a figure, lift the
        # table-heavy chunks (financial-statement rows) above surrounding prose.
        if numeric_intent(query):
            for cid in chunk_map:
                if self._numeric_density.get(cid, 0.0) >= NUMERIC_DENSITY_THRESHOLD:
                    rrf_scores[cid] *= NUMERIC_BOOST

        # Format and return final sorted results
        final_ranked = [
            (rrf_scores[cid], chunk_map[cid])
            for cid in sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        ]

        # Fallback to pure BM25 if RRF is empty (e.g. no dense embedder and query failed)
        if not final_ranked and bm25_ranked:
            return bm25_ranked[:top_k]

        return final_ranked[:top_k]
