"""
Tools (actions the AI can call) that expose the FinancialKnowledgeBase to the agent.

Each tool closes over a single `FinancialKnowledgeBase` instance (built once at
startup) so searching and ingesting (loading new filings) share one in-memory
corpus and index. Tool docstrings double as the descriptions the LLM reads to
decide when to call each one - keep them accurate.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from financial_rag.knowledge_base import FinancialKnowledgeBase


def _short_source(meta: dict, passage_no: int) -> str:
    """Compact citation from metadata only: file name, page (if any), passage number.

    e.g. "AR_29285_RELIANCE_2025_2026.pdf, p.44, passage 1" - no full URL or title.
    """
    url = meta.get("source_url") or ""
    filename = url.split("#")[0].rsplit("/", 1)[-1] or (meta.get("symbol") or "source")
    parts = [filename]
    if meta.get("page"):
        parts.append(f"p.{meta['page']}")
    parts.append(f"passage {passage_no}")
    return ", ".join(parts)


def build_tools(kb: FinancialKnowledgeBase, top_k: int) -> list:
    """Create the agent's list of tools, all bound to this one knowledge base `kb`.

    `top_k` is how many passages a search returns. Returns the tool objects the
    agent can call.
    """

    @tool
    def retrieve_financial_context(
        query: str,
        symbol: Optional[str] = None,
        period: Optional[str] = None,
        section: Optional[str] = None,
    ) -> str:
        """Search the financial knowledge base for passages relevant to a question.

        Returns cited passages from NSE annual reports and quarterly results. Use
        this before answering any factual question about a company's financials.

        Args:
            query: The financial question or keywords (e.g. "operating revenue",
                "crude oil price impact", "earnings per share").
            symbol: Optional NSE ticker to restrict results (e.g. "RELIANCE", "TCS").
            period: Optional fiscal period filter (e.g. "FY 2025-26").
            section: Optional report section (e.g. "Management Discussion and Analysis").
        """
        filters: dict[str, str] = {}
        if symbol:
            filters["symbol"] = symbol.strip().upper()
        if period:
            filters["period"] = period.strip()
        if section:
            filters["section"] = section.strip()

        results = kb.retrieve(query, top_k=top_k, filters=filters or None)

        if not results:
            if kb.is_empty:
                return (
                    "The knowledge base is empty. Use add_company_to_knowledge_base "
                    "to ingest a company's filings first."
                )
            hint = f" (filters applied: {filters})" if filters else ""
            return (
                f"No relevant passages found for '{query}'{hint}. "
                "Try broader terms or remove filters."
            )

        blocks = []
        for i, (score, chunk) in enumerate(results, start=1):
            blocks.append(
                f"[Passage {i}] (relevance {score:.3f})\n"
                f"Source: {_short_source(chunk.metadata, i)}\n"
                f"Content: {chunk.text}"
            )
        return "\n\n".join(blocks)

    @tool
    def add_company_to_knowledge_base(
        symbol: str,
        max_annual_reports: int = 1,
        max_quarterly_filings: int = 4,
    ) -> str:
        """Ingest a company's filings from NSE into the knowledge base.

        Downloads annual report PDFs and quarterly XBRL statements, cleans and
        chunks them with citations, and refreshes the retriever. Call this when the
        user asks about a company not already present.

        Args:
            symbol: NSE ticker symbol (e.g. "RELIANCE", "TCS", "INFY", "HDFCBANK").
            max_annual_reports: How many recent annual reports to fetch (default 1).
            max_quarterly_filings: How many quarterly XBRL filings to fetch (default 4).
        """
        sym = symbol.strip().upper()
        # Already loaded -> skip the expensive re-fetch/re-parse (a small model often
        # calls this defensively; ingesting a present company is slow and pointless).
        if sym in kb.companies():
            return (
                f"{sym} is already in the knowledge base ({kb.size} chunks). No ingestion "
                "needed — use retrieve_financial_context to answer."
            )
        try:
            added = kb.add_company(sym, max_annual_reports, max_quarterly_filings)
        except Exception as exc:  # surface network/parse failures to the model
            return f"Failed to ingest {sym}: {exc}"

        if added == 0:
            return (
                f"No new chunks added for {sym} (already ingested or no filings found). "
                f"Knowledge base has {kb.size} chunks across {kb.companies()}."
            )
        return (
            f"Ingested {added} new chunks for {sym}. "
            f"Knowledge base now has {kb.size} chunks across {kb.companies()}."
        )

    return [retrieve_financial_context, add_company_to_knowledge_base]
