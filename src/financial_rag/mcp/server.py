"""
MCP (Model Context Protocol, a standard way to give AI tools) server that exposes
the financial RAG pipeline as tools any MCP client can call.

Transport: stdio by default (for Claude Desktop, Cursor, and CLI agents).

Run:
    finrag-mcp
    python -m financial_rag.mcp.server

Tools:
  - add_company_to_knowledge_base: fetch + ingest a company's NSE filings.
  - retrieve_financial_chunks:      metadata-aware, citation-backed retrieval.

Retrieval here is BM25-only by default for fast startup (no embedding-model
download). Set MCP_USE_EMBEDDINGS=1 to enable hybrid dense+lexical retrieval.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from fastmcp import FastMCP

from financial_rag.ingestion.pipeline import DEFAULT_DATA_DIR
from financial_rag.knowledge_base import FinancialKnowledgeBase

mcp = FastMCP("Financial-RAG")

# One shared knowledge base for the server's lifetime. Embeddings off by default
# so the server starts instantly; flip MCP_USE_EMBEDDINGS=1 for hybrid retrieval.
_embed_fn = None
if os.getenv("MCP_USE_EMBEDDINGS", "0").strip().lower() in {"1", "true", "yes", "on"}:
    from financial_rag.retrieval.embeddings import load_embed_fn
    _embed_fn = load_embed_fn()

KB = FinancialKnowledgeBase(data_dir=DEFAULT_DATA_DIR, embed_fn=_embed_fn)


@mcp.tool
def add_company_to_knowledge_base(
    symbol: str,
    max_annual_reports: int = 1,
    max_quarterly_filings: int = 4,
) -> dict[str, Any]:
    """
    Ingest a company's financial data from NSE into the RAG knowledge base.
    Downloads annual report PDFs and quarterly XBRL statements, cleans boilerplate,
    chunks the text with citations, and updates the search index.

    Args:
        symbol: NSE ticker symbol (e.g., 'RELIANCE', 'TCS', 'INFY', 'HDFCBANK').
        max_annual_reports: Number of recent annual reports to download (default 1).
        max_quarterly_filings: Number of quarterly XBRL filings to ingest (default 4).

    Returns:
        Summary of chunks added and ingestion status.
    """
    sym = symbol.strip().upper()
    try:
        added = KB.add_company(sym, max_annual_reports, max_quarterly_filings)
        return {
            "status": "success",
            "symbol": sym,
            "new_chunks_added": added,
            "total_corpus_chunks": KB.size,
            "message": f"Ingested {added} financial chunks for {sym}.",
        }
    except Exception as e:
        return {
            "status": "error",
            "symbol": sym,
            "error": str(e),
            "message": f"Failed to ingest data for {sym}: {e}",
        }


@mcp.tool
def retrieve_financial_chunks(
    query: str,
    symbol: Optional[str] = None,
    period: Optional[str] = None,
    section: Optional[str] = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """
    Retrieve grounded, cited financial passages from the ingested NSE knowledge base.

    Args:
        query: Specific financial question or keywords (e.g. 'crude oil energy prices impact', 'standalone revenue').
        symbol: Optional NSE ticker to filter by (e.g. 'RELIANCE').
        period: Optional fiscal period (e.g. 'FY 2025-26', 'quarter ended 31-Dec-2025').
        section: Optional report section (e.g. 'Management Discussion and Analysis', 'Financial Highlights').
        top_k: Number of relevant passages to retrieve (default 4).

    Returns:
        Structured chunks with exact textual quotes, relevance scores, and citation URLs.
    """
    if KB.is_empty:
        return {
            "status": "empty_knowledge_base",
            "results": [],
            "message": "The knowledge base is empty. Call 'add_company_to_knowledge_base' first.",
        }

    filters: dict[str, Any] = {}
    if symbol:
        filters["symbol"] = symbol.strip().upper()
    if period:
        filters["period"] = period.strip()
    if section:
        filters["section"] = section.strip()

    scored_results = KB.retrieve(query, top_k=top_k, filters=filters or None)

    if not scored_results:
        return {
            "status": "not_found",
            "query": query,
            "filters": filters,
            "results": [],
            "message": f"No matches found for '{query}'. Try broader terms or remove filters.",
        }

    payload = [
        {
            "chunk_id": chunk.chunk_id,
            "score": round(score, 4),
            "citation": chunk.citation,
            "content": chunk.text,
            "metadata": chunk.metadata,
        }
        for score, chunk in scored_results
    ]

    return {"status": "success", "query": query, "count": len(payload), "results": payload}


def main() -> None:
    """Console-script entry point: run the stdio MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
