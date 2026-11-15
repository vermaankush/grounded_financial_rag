"""
Cross-encoder reranker - stage 2 of retrieval.

First-stage hybrid retrieval (BM25 + dense) is fast but approximate: it scores the
query and each chunk independently. A cross-encoder instead reads the query and a
chunk *together*, producing a far more accurate relevance score - too expensive to
run over the whole corpus, but ideal for reordering a small candidate set.

Flow:  hybrid retrieve top-N candidates  ->  rerank  ->  keep best top-k for the agent.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..models import Chunk
from .index import extract_header_and_body

# Small, fast, widely-used reranker; strong on CPU. For higher accuracy (and a
# larger download) swap for "BAAI/bge-reranker-base" via RERANK_MODEL.
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Wraps a SentenceTransformers CrossEncoder for query-chunk reranking."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL):
        """Load the named cross-encoder model so later `rerank` calls can score pairs."""
        from sentence_transformers import CrossEncoder  # local import: heavy

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[float, Chunk]],
        top_k: Optional[int] = None,
    ) -> List[Tuple[float, Chunk]]:
        """
        Reorder `(first_stage_score, chunk)` candidates by cross-encoder relevance.

        Returns `(rerank_score, chunk)` pairs sorted best-first, truncated to
        `top_k` (or all of them when `top_k` is None). Scoring uses the chunk body
        only, so the synthetic citation header doesn't skew relevance.
        """
        if not candidates:
            return []

        bodies = [extract_header_and_body(chunk.text)[1] for _, chunk in candidates]
        scores = self.model.predict([(query, body) for body in bodies])

        ranked = sorted(
            ((float(score), chunk) for score, (_, chunk) in zip(scores, candidates)),
            key=lambda pair: pair[0],
            reverse=True,
        )
        return ranked[:top_k] if top_k is not None else ranked


def load_reranker(model_name: str = DEFAULT_RERANK_MODEL) -> Reranker:
    """Factory mirroring `load_embed_fn` - keeps the heavy import out of callers."""
    return Reranker(model_name)
