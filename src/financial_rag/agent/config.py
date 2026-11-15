"""
Runtime configuration for the financial RAG agent.

All settings are plain attributes with sensible defaults, each overridable from
an environment variable (loaded from a local `.env` by the CLI). Keeping this in
one dataclass means "what can I tune?" has a single, readable answer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from financial_rag.ingestion.pipeline import DEFAULT_DATA_DIR


def _env_bool(name: str, default: bool) -> bool:
    """Read an on/off setting from an environment variable.

    Returns ``default`` when the variable is unset; otherwise "0", "false",
    "no", "off" or empty count as False and anything else counts as True.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _gemini_api_key() -> Optional[str]:
    """Find the Google Gemini API key, accepting either common variable name.

    Returns None if neither is set.
    """
    # Accept either name; GEMINI_API_KEY is what the .env documents, GOOGLE_API_KEY
    # is what the underlying library also reads.
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


@dataclass
class AgentConfig:
    """Every tunable setting for the agent (the AI that answers the questions) in one place.

    Each field has a sensible default and can be overridden by an environment
    variable, so this dataclass is the single answer to "what can I change?".
    """

    # --- LLM (Google Gemini) -------------------------------------------------
    # Gemini model id. Swap via AGENT_MODEL, e.g. gemini-2.5-pro (stronger) or
    # gemini-2.0-flash (cheaper/faster).
    model: str = field(default_factory=lambda: os.getenv("AGENT_MODEL", "gemini-2.5-flash"))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_TOKENS", "4096")))
    # Default 0 = deterministic, best for grounded financial answers. Models with
    # fixed sampling (e.g. gemini-3.5-flash-lite) ignore it; the benign warning that
    # emits is silenced by a filter in graph.py.
    temperature: Optional[float] = field(default_factory=lambda: float(os.getenv("AGENT_TEMPERATURE", "0")))
    api_key: Optional[str] = field(default_factory=_gemini_api_key)

    # --- Corpus / retrieval --------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_DATA_DIR", str(DEFAULT_DATA_DIR))))
    top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "4")))

    # Hybrid dense+lexical retrieval is better but downloads/loads an embedding
    # model on startup. Set RAG_USE_EMBEDDINGS=0 for a fast BM25-only start.
    use_embeddings: bool = field(default_factory=lambda: _env_bool("RAG_USE_EMBEDDINGS", True))

    # Stage-2 cross-encoder reranker: reorders a wider candidate pool for precision
    # before chunks reach the LLM. Set RAG_USE_RERANKER=0 to disable.
    use_reranker: bool = field(default_factory=lambda: _env_bool("RAG_USE_RERANKER", True))
    rerank_model: str = field(default_factory=lambda: os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    candidate_k: int = field(default_factory=lambda: int(os.getenv("RAG_CANDIDATE_K", "20")))

    # Faithfulness guardrail: after answering, an LLM judge checks the answer is
    # supported by the retrieved context and flags it if not. Adds one LLM call per
    # answerable turn. Set RAG_USE_GUARDRAIL=0 to disable.
    use_guardrail: bool = field(default_factory=lambda: _env_bool("RAG_USE_GUARDRAIL", True))

    # Dense-retrieval backend: "memory" (numpy, default, zero setup) or "pgvector"
    # (Postgres). pgvector needs DATABASE_URL and implies embeddings on.
    vector_backend: str = field(default_factory=lambda: os.getenv("RAG_VECTOR_BACKEND", "memory"))
    database_url: Optional[str] = field(default_factory=lambda: os.getenv("DATABASE_URL"))

    # Conversation thread id for the agent's in-memory checkpointer.
    thread_id: str = field(default_factory=lambda: os.getenv("AGENT_THREAD_ID", "cli-session"))
