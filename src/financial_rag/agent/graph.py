"""
Builds the ReAct agent (an AI that reasons, calls tools, then answers): Gemini
plus retrieval tools plus strict grounding (answer only from retrieved text).

`build_agent` wires everything together and returns the ready-to-run agent you
invoke with a standard LangGraph message payload. It also returns the knowledge
base so the caller can inspect corpus size / loaded companies.
"""

from __future__ import annotations

import warnings
from typing import Optional

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver

# Some Gemini models (e.g. gemini-3.5-flash-lite) use fixed sampling and emit a
# UserWarning that `temperature` is ignored. We only send temperature when the user
# sets it (see build_llm), but silence this benign upstream warning either way.
warnings.filterwarnings("ignore", message=r".*fixed sampling defaults.*")

from financial_rag.agent.config import AgentConfig
from financial_rag.agent.prompts import SYSTEM_PROMPT
from financial_rag.agent.tools import build_tools
from financial_rag.knowledge_base import FinancialKnowledgeBase
from financial_rag.retrieval.embeddings import load_embed_fn
from financial_rag.retrieval.query import ConversationContext
from financial_rag.retrieval.reranker import load_reranker


def build_knowledge_base(config: AgentConfig) -> FinancialKnowledgeBase:
    """Load the corpus and wire up the optional search helpers.

    Turns on dense embeddings (meaning-based vectors for search), a reranker
    (reorders results for precision) and the chosen vector store, per `config`.
    """
    use_pgvector = config.vector_backend == "pgvector"
    # pgvector needs query embeddings, so force embed_fn on when it's selected.
    embed_fn = load_embed_fn() if (config.use_embeddings or use_pgvector) else None
    reranker = load_reranker(config.rerank_model) if config.use_reranker else None

    vector_store = None
    if use_pgvector:
        from financial_rag.retrieval.pgvector_store import make_vector_store
        vector_store = make_vector_store(config.database_url)

    return FinancialKnowledgeBase(
        data_dir=config.data_dir,
        embed_fn=embed_fn,
        reranker=reranker,
        candidate_k=config.candidate_k,
        vector_store=vector_store,
        chunks_from_store=use_pgvector,  # Postgres is the source of truth in this mode
    )


def build_llm(config: AgentConfig) -> ChatGoogleGenerativeAI:
    """Construct the Gemini chat model (reused by the agent and the guardrail)."""
    kwargs = dict(model=config.model, max_output_tokens=config.max_tokens)
    # Only send temperature when explicitly set; omitting it avoids the warning on
    # models with fixed sampling and keeps the model's own default otherwise.
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    # Pass the key explicitly when provided so GEMINI_API_KEY works even though the
    # library's own default env var is GOOGLE_API_KEY. If unset, the library falls
    # back to GOOGLE_API_KEY / Application Default Credentials.
    if config.api_key:
        kwargs["google_api_key"] = config.api_key
    return ChatGoogleGenerativeAI(**kwargs)


def build_agent(
    config: Optional[AgentConfig] = None,
    kb: Optional[FinancialKnowledgeBase] = None,
    convo: Optional[ConversationContext] = None,
):
    """
    Build the compiled agent.

    `convo` (optional) is a per-conversation memory of the last company/metric, used
    to rewrite terse follow-up queries before retrieval. Single-conversation callers
    (CLI, web UI) pass one; concurrent/stateless callers (eval) leave it None.

    Returns:
        (agent, kb) - the LangGraph app and the FinancialKnowledgeBase it uses.
    """
    config = config or AgentConfig()
    kb = kb or build_knowledge_base(config)

    llm = build_llm(config)
    tools = build_tools(kb, top_k=config.top_k, convo=convo)

    agent = create_agent(
        llm,
        tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=MemorySaver(),  # keeps multi-turn history per thread_id
    )
    return agent, kb
