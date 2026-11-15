"""
Information-retrieval ranking metrics.

All functions take a ranked list of retrieved ids (best-first) and a set of
relevant ids, and return a score in [0, 1]. They are pure and dependency-free so
they can be unit-tested without a corpus or models.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def hit_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """1.0 if at least one relevant id appears in the top-k, else 0.0."""
    relevant = set(relevant_ids)
    return 1.0 if any(rid in relevant for rid in ranked_ids[:k]) else 0.0


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of all relevant ids that appear in the top-k."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    found = sum(1 for rid in ranked_ids[:k] if rid in relevant)
    return found / len(relevant)


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of the top-k that are relevant."""
    if k <= 0:
        return 0.0
    relevant = set(relevant_ids)
    found = sum(1 for rid in ranked_ids[:k] if rid in relevant)
    return found / k


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    """1 / rank of the first relevant id (0.0 if none found)."""
    relevant = set(relevant_ids)
    for i, rid in enumerate(ranked_ids, start=1):
        if rid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Binary-gain normalised discounted cumulative gain over the top-k."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, rid in enumerate(ranked_ids[:k], start=1)
        if rid in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0
