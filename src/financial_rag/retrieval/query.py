"""
Query understanding: turn what a user *typed* into what the retriever should
*search for*.

Three small, dependency-free pieces, all pure functions (easy to unit-test) plus
one tiny stateful helper for follow-up questions:

- `expand_query`  - add the full financial term behind an abbreviation ("PBT" ->
  "profit before tax") so keyword search (BM25) matches the way filings actually
  phrase things. Improves recall without an LLM call.
- `detect_symbols` / `is_comparison` - spot which companies a question is about and
  whether it is a cross-company comparison ("compare RELIANCE vs TCS ...").
- `numeric_intent` - does the question want a figure (so table-heavy passages
  should be favoured)?
- `ConversationContext` - remembers the last company/metric talked about so a terse
  follow-up ("what about TCS?", "and finance costs?") can be rewritten into a
  self-contained query *before* retrieval. This is the "multi-hop" resolver.

Everything here is deterministic: no model calls, no network. The agent's LLM
still does the heavy lifting of forming queries; this layer is a reliable,
testable safety net that also benefits the non-LLM callers (MCP server, eval).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------- #
# Financial synonyms / abbreviations -> the words filings actually use.
# Keys are matched as whole words (case-insensitive); the value is appended to the
# query so BM25 can match either phrasing. Keep values in the language of filings.
# --------------------------------------------------------------------------- #
FINANCIAL_SYNONYMS: dict[str, str] = {
    "pbt": "profit before tax",
    "pat": "profit for the period net profit",
    "npm": "net profit margin",
    "eps": "earnings per share",
    "ebitda": "earnings before interest tax depreciation amortisation",
    "ebit": "earnings before interest and tax",
    "d&a": "depreciation and amortisation",
    "da": "depreciation and amortisation",
    "capex": "capital expenditure",
    "opex": "operating expenses other expenses",
    "yoy": "year on year",
    "y-o-y": "year on year",
    "qoq": "quarter on quarter",
    "topline": "revenue from operations",
    "top-line": "revenue from operations",
    "bottomline": "profit for the period",
    "bottom-line": "profit for the period",
    "turnover": "revenue from operations",
    "sales": "revenue from operations",
    "revenue": "revenue from operations",
    "profit": "profit before tax profit for the period",
    "finance cost": "finance costs",
    "interest cost": "finance costs",
    "interest expense": "finance costs",
    "headcount": "employee benefit expense",
    "wages": "employee benefit expense",
    "salaries": "employee benefit expense",
    "payroll": "employee benefit expense",
    "tax": "tax expense current tax deferred tax",
    "dividend": "dividend declared",
}

_WORD = re.compile(r"[a-z0-9&-]+", re.I)

# Words that signal the user wants a number/figure (favour table-dense passages).
_NUMERIC_INTENT = re.compile(
    r"\b(how much|how many|what was|what were|what is|what are|amount|figure|number|"
    r"total|value|revenue|turnover|sales|profit|loss|income|costs?|expenses?|finance|"
    r"margin|eps|earnings|dividend|taxe?s?|crore|lakh|rs|inr|₹|%|percent|ratio|"
    r"per share|growth|highest|lowest|more than|less than|compare|difference)\b",
    re.I,
)

# Words that signal a cross-entity comparison.
_COMPARE = re.compile(
    r"\b(compare|comparison|versus|vs\.?|against|between|higher|lower|more than|"
    r"less than|difference|better|bigger|greater|which (company|one))\b",
    re.I,
)

# Pronouns / ellipsis that mean "same company/metric as before".
_FOLLOWUP = re.compile(
    r"\b(it|its|it's|they|their|them|that|this|the company|the firm|same|"
    r"also|too|as well|what about|how about|and )\b",
    re.I,
)


def expand_query(query: str) -> str:
    """Append the canonical financial terms behind any abbreviations in `query`.

    The original text is kept first (so exact matches still score), with expansions
    added after. Returns the query unchanged when nothing matches.
    """
    tokens = [t.lower() for t in _WORD.findall(query)]
    text = query.lower()
    additions: list[str] = []
    seen: set[str] = set()
    # Multi-word keys first (e.g. "finance cost"), then single tokens.
    for key, expansion in FINANCIAL_SYNONYMS.items():
        present = key in text if " " in key or "-" in key else key in tokens
        if present and expansion not in seen:
            additions.append(expansion)
            seen.add(expansion)
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


def detect_symbols(query: str, known_symbols: list[str]) -> list[str]:
    """Return the known tickers mentioned in `query`, in the order they appear.

    Matches a ticker (e.g. "TCS") or the distinctive first word of a company name
    (e.g. "Reliance" -> RELIANCE) case-insensitively. `known_symbols` is the set of
    companies actually in the corpus, so unrelated capitalised words are ignored.
    """
    text = query.lower()
    hits: list[tuple[int, str]] = []
    for sym in known_symbols:
        s = sym.lower()
        pos = text.find(s)
        if pos >= 0:
            hits.append((pos, sym))
            continue
        # "RELIANCE" also matches a query that says "reliance industries".
        head = s.split()[0]
        if len(head) >= 4:
            m = re.search(rf"\b{re.escape(head)}\b", text)
            if m:
                hits.append((m.start(), sym))
    # De-dup keeping first occurrence, ordered by position in the query.
    out: list[str] = []
    for _, sym in sorted(hits):
        if sym not in out:
            out.append(sym)
    return out


def is_comparison(query: str, symbols: Optional[list[str]] = None) -> bool:
    """True when the query compares entities (>=2 companies, or a compare keyword)."""
    if symbols and len(symbols) >= 2:
        return True
    return bool(_COMPARE.search(query))


def numeric_intent(query: str) -> bool:
    """True when the query asks for a figure, so table-dense passages should win."""
    return bool(_NUMERIC_INTENT.search(query))


@dataclass
class ConversationContext:
    """Remembers the last company/metric discussed, to rewrite follow-up queries.

    A ReAct agent usually restates the company in each tool call, but small models
    often issue a terse follow-up ("and finance costs?") that drops it. `resolve`
    fills those back in from the previous turn, so retrieval still filters to the
    right company. One instance per conversation (per chat thread); call `reset` on
    a new conversation. Deliberately *not* shared across concurrent threads.
    """

    last_symbols: list[str] = field(default_factory=list)
    last_metric: Optional[str] = None

    def reset(self) -> None:
        """Forget everything (used when a conversation is restarted)."""
        self.last_symbols = []
        self.last_metric = None

    def note(self, symbols: Optional[list[str]] = None, metric: Optional[str] = None) -> None:
        """Record the company(ies)/metric used this turn, for the next follow-up."""
        if symbols:
            self.last_symbols = list(symbols)
        if metric:
            self.last_metric = metric

    def resolve(self, query: str, known_symbols: list[str]) -> tuple[str, list[str]]:
        """Rewrite a follow-up query into a self-contained one, using recent context.

        Returns `(effective_query, symbols)`:
        - If the query names no known company but *looks* like a follow-up and we
          saw a company last turn, carry that company forward.
        - If the query carries no metric words at all (e.g. just "and for TCS?") and
          we have a remembered metric, append it so retrieval has something to match.
        """
        symbols = detect_symbols(query, known_symbols)
        effective = query
        if not symbols and self.last_symbols and _FOLLOWUP.search(query):
            symbols = list(self.last_symbols)
        # If the follow-up has no financial words of its own, reuse the last metric.
        if self.last_metric and not _NUMERIC_INTENT.search(query):
            effective = f"{query} {self.last_metric}".strip()
        return effective, symbols
