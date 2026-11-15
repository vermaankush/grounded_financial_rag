"""
Retrieval evaluation: quantify the lift from hybrid search and reranking.

Runs the same questions through three configurations - BM25 only, hybrid
(BM25 + dense), and hybrid + cross-encoder reranker - and reports mean ranking
metrics so the reranker's contribution is measurable, not assumed.

No API key or network required (embedding/reranker models download on first use).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..models import Chunk
from ..retrieval.index import FinancialRetriever
from ..retrieval.reranker import DEFAULT_RERANK_MODEL, Reranker, load_reranker
from . import metrics
from .dataset import EvalQuery


@dataclass
class ConfigScores:
    """The average metric scores for one search setup (e.g. "BM25 only"), used to compare setups side by side."""
    name: str
    scores: dict[str, float]


def _rank_ids(
    query: EvalQuery,
    retriever: FinancialRetriever,
    reranker: Optional[Reranker],
    candidate_k: int,
) -> list[str]:
    """Return the ranked chunk-id list this config produces for a query."""
    candidates = retriever.retrieve(query.question, top_k=candidate_k)
    if reranker and candidates:
        candidates = reranker.rerank(query.question, candidates, top_k=None)
    return [chunk.chunk_id for _, chunk in candidates]


def _score_config(
    name: str,
    retriever: FinancialRetriever,
    reranker: Optional[Reranker],
    queries: list[EvalQuery],
    chunks: list[Chunk],
    k: int,
    candidate_k: int,
) -> ConfigScores:
    """Run every answerable question through one search setup and average its ranking metrics. Questions with no matching chunk in the corpus are skipped so they don't drag the averages down."""
    agg = {f"Hit@{k}": 0.0, f"Recall@{k}": 0.0, "MRR": 0.0, f"nDCG@{k}": 0.0}
    counted = 0
    for q in queries:
        relevant = q.relevant_chunk_ids(chunks)
        if not relevant:  # unlabelled / no match in corpus -> skip, don't distort means
            continue
        ranked = _rank_ids(q, retriever, reranker, candidate_k)
        agg[f"Hit@{k}"] += metrics.hit_at_k(ranked, relevant, k)
        agg[f"Recall@{k}"] += metrics.recall_at_k(ranked, relevant, k)
        agg["MRR"] += metrics.reciprocal_rank(ranked, relevant)
        agg[f"nDCG@{k}"] += metrics.ndcg_at_k(ranked, relevant, k)
        counted += 1

    if counted:
        agg = {m: v / counted for m, v in agg.items()}
    return ConfigScores(name=name, scores=agg)


def evaluate_retrieval(
    chunks: list[Chunk],
    queries: list[EvalQuery],
    embed_fn=None,
    k: int = 4,
    candidate_k: int = 20,
    use_reranker: bool = True,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    embed_cache_path=None,
    embed_model_id: str = "",
    reranker: Optional[Reranker] = None,
) -> list[ConfigScores]:
    """
    Evaluate BM25, hybrid, and hybrid+reranker over the answerable queries.

    `embed_fn` (from load_embed_fn) is required for the hybrid/rerank configs; if
    None, only BM25 is evaluated. `embed_cache_path`/`embed_model_id` let the hybrid
    config reuse the on-disk embedding cache instead of re-embedding the corpus.
    """
    answerable = [q for q in queries if q.answerable]
    results: list[ConfigScores] = []

    bm25 = FinancialRetriever(chunks, embed_fn=None)
    results.append(_score_config("BM25 only", bm25, None, answerable, chunks, k, candidate_k))

    if embed_fn is not None:
        hybrid = FinancialRetriever(
            chunks, embed_fn=embed_fn, embed_cache_path=embed_cache_path, embed_model_id=embed_model_id
        )
        results.append(
            _score_config("Hybrid (BM25+dense)", hybrid, None, answerable, chunks, k, candidate_k)
        )
        if use_reranker:
            reranker = reranker or load_reranker(rerank_model)
            results.append(
                _score_config("Hybrid + Reranker", hybrid, reranker, answerable, chunks, k, candidate_k)
            )

    return results


def format_table(results: list[ConfigScores]) -> str:
    """Render config scores as an aligned text table."""
    if not results:
        return "(no results)"
    metric_names = list(results[0].scores.keys())
    name_w = max(len(r.name) for r in results) + 2
    header = "Config".ljust(name_w) + "".join(m.rjust(11) for m in metric_names)
    lines = [header, "-" * len(header)]
    for r in results:
        row = r.name.ljust(name_w) + "".join(f"{r.scores[m]:.3f}".rjust(11) for m in metric_names)
        lines.append(row)
    return "\n".join(lines)
