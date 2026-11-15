"""
financial_rag - a citation-grounded financial Q&A agent.

The package is organized around the agent (the product) with retrieval and
ingestion as supporting layers:

    financial_rag.agent        LangGraph agent: Gemini + retrieval tools + grounding
    financial_rag.knowledge_base   FinancialKnowledgeBase facade (corpus + retriever)
    financial_rag.retrieval    hybrid BM25 + dense retrieval, embeddings
    financial_rag.ingestion    NSE fetch -> clean -> chunk pipeline + parsers
    financial_rag.cli          command-line entry points (chat, ingest)
    financial_rag.mcp          Model Context Protocol server
"""

__version__ = "0.1.0"
