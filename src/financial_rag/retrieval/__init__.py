"""
Two-stage retrieval:
  1. Hybrid recall  - field-weighted BM25 + dense embeddings fused via RRF.
  2. Rerank         - a cross-encoder reorders the candidates for precision.
"""

from .index import BM25Index, FinancialRetriever
from .pgvector_store import PgVectorStore, make_vector_store
from .reranker import DEFAULT_RERANK_MODEL, Reranker, load_reranker

__all__ = [
    "BM25Index",
    "FinancialRetriever",
    "Reranker",
    "load_reranker",
    "DEFAULT_RERANK_MODEL",
    "PgVectorStore",
    "make_vector_store",
]
