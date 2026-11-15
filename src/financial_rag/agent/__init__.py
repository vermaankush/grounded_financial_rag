"""
Agent layer (the AI that answers questions): turns the RAG knowledge base
(a searchable store of filing text) into a conversational financial analyst
that cites its sources, powered by Google Gemini and LangGraph (a library for
building multi-step AI workflows).

Public entry points:
    build_agent(...)   -> a ready-to-run agent wired to its retrieval tools
    AgentConfig        -> runtime settings (model, data dir, embeddings, top_k)
"""

from .config import AgentConfig
from .graph import build_agent, build_knowledge_base, build_llm
from .guardrail import FaithfulnessVerdict, check_faithfulness, is_abstention
from .session import answer_and_sources, message_text

__all__ = [
    "AgentConfig",
    "build_agent",
    "build_knowledge_base",
    "build_llm",
    "answer_and_sources",
    "message_text",
    "check_faithfulness",
    "FaithfulnessVerdict",
    "is_abstention",
]
