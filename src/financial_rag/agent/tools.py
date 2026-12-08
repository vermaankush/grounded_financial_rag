"""
Tools (actions the AI can call) that expose the FinancialKnowledgeBase to the agent.

Each tool closes over a single `FinancialKnowledgeBase` instance (built once at
startup) so searching, numeric lookup, and ingesting (loading new filings) share
one in-memory corpus and index. Tool docstrings double as the descriptions the LLM
reads to decide when to call each one - keep them accurate.

Three tools:
  - `retrieve_financial_context` - hybrid text search (supports several companies
    at once for comparisons; resolves terse follow-ups from conversation history).
  - `lookup_financial_metric`    - exact numbers from the structured fact table,
    ideal for "what was X?" and lining a metric up across companies.
  - `add_company_to_knowledge_base` - ingest a company's NSE filings on demand.
"""

from __future__ import annotations

from typing import List, Optional, Union

from langchain_core.tools import tool

from financial_rag.knowledge_base import FinancialKnowledgeBase
from financial_rag.retrieval.facts import canonical_metric
from financial_rag.retrieval.query import ConversationContext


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


def _as_symbol_list(
    symbol: Optional[str],
    symbols: Optional[Union[str, List[str]]],
) -> List[str]:
    """Normalise the `symbol`/`symbols` arguments into an upper-cased ticker list.

    Accepts a single ticker, a Python list, or a comma/space-separated string
    ("RELIANCE, TCS"), and de-duplicates while preserving order.
    """
    raw: list[str] = []
    if symbols:
        raw = symbols if isinstance(symbols, list) else [symbols]
        # Split any "A, B" strings a model might pass as one item.
        raw = [part for item in raw for part in str(item).replace(",", " ").split()]
    if symbol:
        raw.append(symbol)
    out: list[str] = []
    for s in raw:
        t = s.strip().upper()
        if t and t not in out:
            out.append(t)
    return out


def build_tools(
    kb: FinancialKnowledgeBase,
    top_k: int,
    convo: Optional[ConversationContext] = None,
) -> list:
    """Create the agent's list of tools, all bound to this one knowledge base `kb`.

    `top_k` is how many passages a search returns. `convo` (optional) carries the
    last company/metric discussed so terse follow-ups can be rewritten before
    retrieval; pass one per conversation (the CLI and web UI do), omit it for
    stateless/concurrent callers (the eval harness).
    """

    def _format_passages(results) -> str:
        blocks = []
        for i, (score, chunk) in enumerate(results, start=1):
            blocks.append(
                f"[Passage {i}] (relevance {score:.3f})\n"
                f"Source: {_short_source(chunk.metadata, i)}\n"
                f"Content: {chunk.text}"
            )
        return "\n\n".join(blocks)

    @tool
    def retrieve_financial_context(
        query: str,
        symbol: Optional[str] = None,
        symbols: Optional[List[str]] = None,
        period: Optional[str] = None,
        section: Optional[str] = None,
    ) -> str:
        """Search the financial knowledge base for passages relevant to a question.

        Returns cited passages from NSE annual reports and quarterly results. Use
        this before answering any factual question about a company's financials.
        For narrative/qualitative questions ("why did margins change?"), prefer this
        tool; for a precise single figure, prefer `lookup_financial_metric`.

        Args:
            query: The financial question or keywords (e.g. "operating revenue",
                "crude oil price impact", "earnings per share").
            symbol: Optional NSE ticker to restrict results (e.g. "RELIANCE").
            symbols: Optional list of tickers to compare in one call
                (e.g. ["RELIANCE", "TCS"]) - each is retrieved and the passages are
                grouped by company so you can compare them.
            period: Optional fiscal period filter (e.g. "FY 2025-26").
            section: Optional report section (e.g. "Management Discussion and Analysis").
        """
        syms = _as_symbol_list(symbol, symbols)
        effective_query = query

        # Resolve terse follow-ups ("and finance costs?") from conversation history.
        if convo is not None and not syms:
            effective_query, syms = convo.resolve(query, kb.companies())

        base_filters: dict[str, str] = {}
        if period:
            base_filters["period"] = period.strip()
        if section:
            base_filters["section"] = section.strip()

        if kb.is_empty:
            return (
                "The knowledge base is empty. Use add_company_to_knowledge_base "
                "to ingest a company's filings first."
            )

        # Remember this turn's company/metric so the next follow-up can reuse them.
        if convo is not None:
            canon = canonical_metric(query)
            convo.note(symbols=syms or None,
                       metric=canon if canon in kb.facts.metrics() else None)

        # Multi-company: retrieve per ticker and group, so a comparison sees each side.
        if len(syms) > 1:
            sections = []
            for sym in syms:
                results = kb.retrieve(effective_query, top_k=top_k, filters={**base_filters, "symbol": sym})
                body = _format_passages(results) if results else "(no relevant passages found)"
                sections.append(f"=== {sym} ===\n{body}")
            return "\n\n".join(sections)

        filters = dict(base_filters)
        if syms:
            filters["symbol"] = syms[0]
        results = kb.retrieve(effective_query, top_k=top_k, filters=filters or None)
        if not results:
            hint = f" (filters applied: {filters})" if filters else ""
            return (
                f"No relevant passages found for '{query}'{hint}. "
                "Try broader terms or remove filters."
            )
        return _format_passages(results)

    @tool
    def lookup_financial_metric(
        metric: str,
        symbols: Optional[List[str]] = None,
        symbol: Optional[str] = None,
        period: Optional[str] = None,
    ) -> str:
        """Look up an exact financial figure from the structured numbers table.

        Use this for precise metric questions ("What was RELIANCE's profit before
        tax?") and especially for comparing one metric across companies ("Compare
        revenue for RELIANCE and TCS") - it returns the exact values so you don't
        have to read a number out of prose. Figures come from the companies'
        quarterly results (XBRL). If a metric or company isn't found here, fall back
        to retrieve_financial_context.

        Args:
            metric: The metric name or common abbreviation (e.g. "revenue from
                operations", "profit before tax", "PBT", "EPS", "finance costs").
            symbols: Tickers to include (e.g. ["RELIANCE", "TCS"]). Pass two or more
                to get a side-by-side comparison of the latest period for each.
            symbol: A single ticker (alternative to `symbols`).
            period: Optional period substring to pin the figure (e.g. "2024-12-31").
                Omit to get the most recent reported period.
        """
        syms = _as_symbol_list(symbol, symbols)
        if kb.facts.is_empty:
            return "No structured figures are available. Use retrieve_financial_context instead."

        if len(syms) >= 2:
            facts = kb.compare_metric(metric, syms, period=period or None)
        else:
            facts = kb.lookup_metric(
                metric=metric, symbols=syms or None, period=period or None,
                latest_only=not period,
            )

        if not facts:
            avail_m = ", ".join(kb.facts.metrics()[:12])
            avail_s = ", ".join(kb.facts.symbols())
            return (
                f"No figure found for '{metric}'"
                + (f" for {', '.join(syms)}" if syms else "")
                + (f" in period '{period}'" if period else "")
                + f". Available companies: {avail_s or '(none)'}. "
                f"Available metrics include: {avail_m}. "
                "For narrative or annual-report figures, use retrieve_financial_context."
            )

        lines = ["Structured figures (from quarterly results):"]
        for f in facts:
            basis = f" {f.basis.lower()}" if f.basis else ""
            lines.append(
                f"- {f.symbol} — {f.metric}: {f.display} "
                f"({f.period or 'period n/a'}{basis})"
            )
        return "\n".join(lines)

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

    return [retrieve_financial_context, lookup_financial_metric, add_company_to_knowledge_base]
