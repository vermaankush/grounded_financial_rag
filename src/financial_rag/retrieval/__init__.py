"""
Two-stage retrieval:
  1. Hybrid recall  - field-weighted BM25 + dense embeddings fused via RRF.
  2. Rerank         - a cross-encoder reorders the candidates for precision.
"""

from .facts import FinancialFactStore, canonical_metric, extract_facts_from_chunks
from .index import BM25Index, FinancialRetriever, numeric_density
from .pgvector_store import PgVectorStore, make_vector_store
from .query import ConversationContext, detect_symbols, expand_query, is_comparison, numeric_intent
from .reranker import DEFAULT_RERANK_MODEL, Reranker, load_reranker

__all__ = [
    "BM25Index",
    "FinancialRetriever",
    "numeric_density",
    "Reranker",
    "load_reranker",
    "DEFAULT_RERANK_MODEL",
    "PgVectorStore",
    "make_vector_store",
    "FinancialFactStore",
    "canonical_metric",
    "extract_facts_from_chunks",
    "ConversationContext",
    "detect_symbols",
    "expand_query",
    "is_comparison",
    "numeric_intent",
]
