"""
Ranking metrics (numbers that score how good a search result list is).

Each function is given the ids the search returned, ordered best-first, plus the
set of ids that are actually relevant, and returns a score between 0 and 1
(higher is better). The functions are pure and have no dependencies, so they can
be unit-tested with plain lists, no corpus or models needed.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def hit_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Did we find anything useful? Returns 1.0 if any relevant id is in the top k results, else 0.0."""
    relevant = set(relevant_ids)
    return 1.0 if any(rid in relevant for rid in ranked_ids[:k]) else 0.0


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """How many of the relevant results did we catch? The share of all relevant ids that land in the top k."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    found = sum(1 for rid in ranked_ids[:k] if rid in relevant)
    return found / len(relevant)


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    """How high was the first good hit? 1/rank of the first relevant id (1.0 at the top, 0.0 if none found). Averaged over many queries this gives MRR (mean reciprocal rank)."""
    relevant = set(relevant_ids)
    for i, rid in enumerate(ranked_ids, start=1):
        if rid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """
    nDCG@k (quality score that rewards putting good hits near the top).

    Adds up a reward for each relevant id in the top k, shrinking the reward the
    lower down it sits, then divides by the best score possible so 1.0 means the
    relevant results are ranked as high as they could be.
    """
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
