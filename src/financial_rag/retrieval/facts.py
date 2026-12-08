"""
Structured numeric facts extracted from the corpus - the "numeric-aware" layer.

Hybrid text retrieval is great at finding the *passage* that discusses a number,
but a grounded financial answer often needs the *exact figure* for a named metric,
and comparisons need the same metric lined up across companies and periods. This
module turns the clean, structured quarterly-results text (which we generate from
XBRL in a fixed `Label: value unit` layout) into a small table of
`FinancialFact`s, and serves lookups over it.

Pipeline:
  financial_results chunks  --extract_facts_from_chunks-->  list[FinancialFact]
                            --save/load_facts-->  data/facts.jsonl
  FinancialFactStore(facts) --lookup / compare-->  the numeric tool's answers

Metric names are *canonicalised* (e.g. "Profit Before Tax", "PBT" and "profit
before tax" all map to one key) so a user phrase lines up with a filing label.
Everything is deterministic and offline: if `facts.jsonl` is missing, the store is
rebuilt straight from `chunks.jsonl`, so it always works on the committed corpus.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional

from ..models import Chunk, FinancialFact

FACTS_FILENAME = "facts.jsonl"

# --------------------------------------------------------------------------- #
# Metric canonicalisation
# --------------------------------------------------------------------------- #
# Ordered (specific first): the first pattern whose words appear in a label wins.
# Each entry is (regex over the lowercased label, canonical metric name).
_CANON_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"revenue.*operation|operating revenue|turnover|net sales"), "revenue from operations"),
    (re.compile(r"other income"), "other income"),
    (re.compile(r"^total income$|^income$|total income"), "total income"),
    (re.compile(r"cost of materials"), "cost of materials consumed"),
    (re.compile(r"purchase.*stock-in-trade"), "purchases of stock-in-trade"),
    (re.compile(r"employee benefit"), "employee benefit expense"),
    (re.compile(r"finance cost|interest (cost|expense)"), "finance costs"),
    (re.compile(r"depreciat|amortis"), "depreciation and amortisation"),
    (re.compile(r"other expense"), "other expenses"),
    (re.compile(r"^total expenses?$|^expenses$|total expenses"), "total expenses"),
    (re.compile(r"profit before exceptional"), "profit before exceptional items and tax"),
    (re.compile(r"exceptional"), "exceptional items"),
    (re.compile(r"profit before tax|pbt"), "profit before tax"),
    (re.compile(r"current tax"), "current tax"),
    (re.compile(r"deferred tax"), "deferred tax"),
    (re.compile(r"tax expense|total tax|^tax$|income tax"), "tax expense"),
    (re.compile(r"profit (for|after)|net profit|\bpat\b|profit.*period"), "profit for the period"),
    (re.compile(r"earnings.*per share|per share.*earnings|\beps\b"), "earnings per share"),
    (re.compile(r"dividend"), "dividend"),
    (re.compile(r"paid-?up|paid up (equity|share)"), "paid-up equity share capital"),
]

# Short abbreviations a user might type, normalised before matching the rules above.
_USER_ABBREV: dict[str, str] = {
    "pbt": "profit before tax",
    "pat": "profit for the period",
    "eps": "earnings per share",
    "revenue": "revenue from operations",
    "sales": "revenue from operations",
    "turnover": "revenue from operations",
    "topline": "revenue from operations",
    "profit": "profit for the period",
    "net profit": "profit for the period",
    "d&a": "depreciation and amortisation",
    "finance cost": "finance costs",
    "interest": "finance costs",
    "tax": "tax expense",
    "dividend": "dividend",
}

# Parse a formatted value line: "Revenue From Operations: ₹128,260.00 crore".
_VALUE_LINE = re.compile(
    r"^(?P<label>[A-Za-z][A-Za-z0-9 ,/&().'-]+?):\s*"
    r"(?P<sign>-|\()?₹?\s*(?P<num>[\d,]+(?:\.\d+)?)\)?\s*"
    r"(?P<unit>crore|per share)?\s*$",
    re.I,
)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def canonical_metric(label: str) -> str:
    """Normalise a filing label *or* a user phrase to a canonical metric name.

    Falls back to the cleaned-up lowercase label when nothing matches, so even an
    unrecognised line is still looked-up-able by its own words.
    """
    text = re.sub(r"\s+", " ", label.strip().lower())
    text = _USER_ABBREV.get(text, text)
    for pattern, canon in _CANON_RULES:
        if pattern.search(text):
            return canon
    return text


def _header_body(text: str) -> tuple[str, str]:
    """Split a chunk's "[header]\\nbody" into (header, body)."""
    if text.startswith("[") and "]\n" in text:
        i = text.index("]\n")
        return text[1:i], text[i + 2:]
    return "", text


def _basis(meta: dict) -> str:
    """Read standalone/consolidated from the chunk's title (facts carry no basis field)."""
    title = (meta.get("title") or "").lower()
    if "consolidated" in title:
        return "Consolidated"
    if "standalone" in title:
        return "Standalone"
    return ""


def _period_end(period: str) -> Optional[str]:
    """The latest ISO date in a period string, used to find the most recent figure."""
    dates = _DATE.findall(period or "")
    return max(dates) if dates else None


def extract_facts_from_chunks(chunks: Iterable[Chunk]) -> list[FinancialFact]:
    """Pull structured numbers out of the quarterly-results chunks.

    Only `financial_results` chunks are mined (their body is the fixed
    `Label: value unit` layout we generate from XBRL); annual-report prose is left
    to text retrieval. Duplicates from chunk overlap are removed, keeping the first
    seen value for each (company, metric, period, basis).
    """
    facts: list[FinancialFact] = []
    seen: set[tuple] = set()
    for chunk in chunks:
        meta = chunk.metadata or {}
        if meta.get("doc_type") != "financial_results":
            continue
        basis = _basis(meta)
        period = meta.get("period") or ""
        period_end = _period_end(period)
        _, body = _header_body(chunk.text)
        for line in body.splitlines():
            m = _VALUE_LINE.match(line.strip())
            if not m:
                continue
            label = m.group("label").strip()
            try:
                value = float(m.group("num").replace(",", ""))
            except ValueError:
                continue
            if m.group("sign"):  # leading "-" or "(" denotes a negative figure
                value = -value
            unit = (m.group("unit") or "").lower()
            canon = canonical_metric(label)
            key = (meta.get("symbol"), canon, period, basis)
            if key in seen:
                continue
            seen.add(key)
            if unit == "crore":
                display = f"₹{value:,.2f} crore"
            elif unit == "per share":
                display = f"₹{value:,.2f} per share"
            else:
                display = f"{value:,.2f}"
            facts.append(FinancialFact(
                symbol=meta.get("symbol", ""),
                company=meta.get("company", ""),
                metric=label,
                canonical_metric=canon,
                value=value,
                display=display,
                unit=unit,
                period=period,
                period_end=period_end,
                basis=basis,
                doc_type="financial_results",
                source_url=meta.get("source_url", ""),
                filing_date=meta.get("filing_date"),
            ))
    return facts


def save_facts(path: Path, facts: list[FinancialFact]) -> None:
    """Write facts to `facts.jsonl`, one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for f in facts:
            fh.write(json.dumps(asdict(f), ensure_ascii=False) + "\n")


def load_facts(path: Path) -> list[FinancialFact]:
    """Read a `facts.jsonl` file back into FinancialFact objects (ignores blanks)."""
    with path.open(encoding="utf-8") as fh:
        return [FinancialFact(**json.loads(line)) for line in fh if line.strip()]


class FinancialFactStore:
    """A queryable table of structured numbers, with metric/period/company filters."""

    def __init__(self, facts: list[FinancialFact]):
        self.facts = facts

    # ------------------------------------------------------------- builders --
    @classmethod
    def from_jsonl(cls, path: Path) -> "FinancialFactStore":
        """Load from `facts.jsonl` if present, else an empty store."""
        return cls(load_facts(path) if path.exists() else [])

    @classmethod
    def from_chunks(cls, chunks: Iterable[Chunk]) -> "FinancialFactStore":
        """Build directly from corpus chunks (the offline fallback, no file needed)."""
        return cls(extract_facts_from_chunks(chunks))

    # ---------------------------------------------------------------- shape --
    @property
    def is_empty(self) -> bool:
        return not self.facts

    def symbols(self) -> list[str]:
        """Distinct companies that have at least one fact."""
        return sorted({f.symbol for f in self.facts if f.symbol})

    def metrics(self) -> list[str]:
        """Distinct canonical metric names available."""
        return sorted({f.canonical_metric for f in self.facts})

    # -------------------------------------------------------------- queries --
    def lookup(
        self,
        metric: Optional[str] = None,
        symbols: Optional[list[str]] = None,
        period: Optional[str] = None,
        latest_only: bool = False,
    ) -> list[FinancialFact]:
        """Return the facts matching the given metric / companies / period.

        - `metric` is canonicalised, then matched against each fact's canonical name
          (exact first; otherwise a substring match so partial phrases still work).
        - `symbols` restricts to those tickers; `period` is a case-insensitive
          substring match on the period text (e.g. "2024-12-31").
        - `latest_only` keeps just the most recent period per (company, metric).
        """
        canon = canonical_metric(metric) if metric else None
        syms = {s.strip().upper() for s in symbols} if symbols else None
        results: list[FinancialFact] = []
        for f in self.facts:
            if syms and f.symbol not in syms:
                continue
            if period and period.lower() not in f.period.lower():
                continue
            if canon and canon != f.canonical_metric and canon not in f.canonical_metric:
                continue
            results.append(f)
        if latest_only:
            results = self._latest_per_group(results)
        # Stable, readable ordering: company, then metric, then newest period first.
        results.sort(key=lambda f: (f.symbol, f.canonical_metric, f.period_end or ""), reverse=False)
        return results

    def compare(
        self,
        metric: str,
        symbols: list[str],
        period: Optional[str] = None,
    ) -> list[FinancialFact]:
        """One figure per company for `metric` - the newest period unless `period` is
        given - so two companies can be lined up and compared like-for-like.

        Picks a consistent basis across companies (Consolidated, the group-level
        headline, is preferred over Standalone) so the comparison isn't apples to
        oranges; within that, the most recent period wins.
        """
        hits = self.lookup(metric=metric, symbols=symbols, period=period)
        # Prefer the basis that the most companies report, defaulting to Consolidated.
        bases = {f.basis for f in hits if f.basis}
        preferred = "Consolidated" if "Consolidated" in bases else ("Standalone" if "Standalone" in bases else "")

        def rank(f: FinancialFact) -> tuple:
            # Higher is better: matching the preferred basis, then the newest period.
            return (f.basis == preferred, f.period_end or "")

        best: dict[str, FinancialFact] = {}
        for f in hits:
            cur = best.get(f.symbol)
            if cur is None or rank(f) > rank(cur):
                best[f.symbol] = f
        order = {s.strip().upper(): i for i, s in enumerate(symbols)}
        return sorted(best.values(), key=lambda f: order.get(f.symbol, 99))

    @staticmethod
    def _latest_per_group(facts: list[FinancialFact]) -> list[FinancialFact]:
        """Keep only the most recent period for each (symbol, metric, basis)."""
        best: dict[tuple, FinancialFact] = {}
        for f in facts:
            key = (f.symbol, f.canonical_metric, f.basis)
            cur = best.get(key)
            if cur is None or (f.period_end or "") > (cur.period_end or ""):
                best[key] = f
        return list(best.values())
