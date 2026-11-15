"""
Smoke tests that run without an API key or network access.

They exercise the retrieval path end to end (corpus load -> BM25 retrieval) and
verify the agent's tools can be built and invoked. They skip gracefully if the
corpus hasn't been built yet.
"""

from pathlib import Path

import pytest

from financial_rag.ingestion.pipeline import DEFAULT_DATA_DIR
from financial_rag.knowledge_base import FinancialKnowledgeBase

CORPUS_EXISTS = (DEFAULT_DATA_DIR / "chunks.jsonl").exists()
needs_corpus = pytest.mark.skipif(not CORPUS_EXISTS, reason="corpus not built (run finrag-ingest)")


def test_imports():
    """All public modules import cleanly."""
    import financial_rag.agent  # noqa: F401
    import financial_rag.mcp.server  # noqa: F401
    from financial_rag.agent.tools import build_tools  # noqa: F401


@needs_corpus
def test_knowledge_base_loads():
    kb = FinancialKnowledgeBase()  # BM25-only (no embed_fn) -> fast, no downloads
    assert kb.size > 0
    assert kb.companies()


@needs_corpus
def test_retrieval_returns_cited_chunks():
    kb = FinancialKnowledgeBase()
    results = kb.retrieve("revenue from operations", top_k=3)
    assert results, "expected at least one hit"
    for score, chunk in results:
        assert chunk.citation
        assert chunk.text


@needs_corpus
def test_retrieve_tool_is_grounded():
    kb = FinancialKnowledgeBase()
    from financial_rag.agent.tools import build_tools

    tools = {t.name: t for t in build_tools(kb, top_k=2)}
    out = tools["retrieve_financial_context"].invoke({"query": "operating revenue"})
    assert "Source:" in out        # compact citation: file name, page, passage number
    assert "passage 1" in out.lower()
