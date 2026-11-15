"""Unit tests for ranking metrics and dataset relevance (pure, no models/network)."""

from financial_rag.evaluation import metrics
from financial_rag.evaluation.dataset import EvalQuery
from financial_rag.models import Chunk


def _chunk(cid: str, text: str, symbol: str = "RELIANCE") -> Chunk:
    return Chunk(chunk_id=cid, text=text, citation="c", metadata={"symbol": symbol})


def test_hit_and_recall():
    ranked = ["a", "b", "c", "d"]
    relevant = {"c", "x"}
    assert metrics.hit_at_k(ranked, relevant, 4) == 1.0
    assert metrics.hit_at_k(ranked, relevant, 2) == 0.0  # c is at rank 3
    assert metrics.recall_at_k(ranked, relevant, 4) == 0.5  # 1 of 2 relevant found


def test_reciprocal_rank():
    assert metrics.reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert metrics.reciprocal_rank(["a", "b"], {"z"}) == 0.0


def test_ndcg_rewards_higher_ranking():
    relevant = {"a"}
    top = metrics.ndcg_at_k(["a", "b", "c"], relevant, 3)   # relevant at rank 1
    low = metrics.ndcg_at_k(["b", "c", "a"], relevant, 3)   # relevant at rank 3
    assert top == 1.0
    assert low < top


def test_empty_relevant_is_zero():
    assert metrics.recall_at_k(["a"], set(), 1) == 0.0
    assert metrics.ndcg_at_k(["a"], set(), 1) == 0.0


def test_dataset_relevance_by_keyword_and_symbol():
    chunks = [
        _chunk("1", "Revenue From Operations was 100 crore"),
        _chunk("2", "Finance Cost was 5 crore"),
        _chunk("3", "Revenue From Operations", symbol="TCS"),
    ]
    q = EvalQuery(id="q", question="revenue", answerable=True,
                  expected_keywords=["revenue from operations"], symbol="RELIANCE")
    assert q.relevant_chunk_ids(chunks) == {"1"}  # symbol filter excludes the TCS chunk


def test_unanswerable_has_no_relevant_chunks():
    chunks = [_chunk("1", "anything")]
    q = EvalQuery(id="q", question="x", answerable=False, expected_keywords=[], symbol="INFY")
    assert q.relevant_chunk_ids(chunks) == set()
