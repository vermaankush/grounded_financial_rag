"""
LangGraph agent layer: turns the RAG knowledge base into a conversational,
citation-grounded financial analyst powered by Google Gemini.

Public entry points:
    build_agent(...)   -> a compiled LangGraph agent with retrieval tools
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
