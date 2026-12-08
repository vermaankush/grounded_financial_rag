"""
Core data records shared across the system.

These are the small, plain objects that move between ingestion, retrieval, and
the agent: a `Passage` (raw text plus its metadata) and a `Chunk` (a retrievable,
citable piece of a document).
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Passage:
    """A span of document text with its loose metadata, before it becomes a Chunk."""

    text: str
    meta: dict


@dataclass
class Chunk:
    """A retrievable piece of a document: its text, a human-readable citation, and
    metadata (symbol, section, page, source URL). `chunk_id` is a stable id derived
    from the text, so editing the text gives a new id."""

    chunk_id: str
    text: str
    citation: str
    metadata: dict


@dataclass
class FinancialFact:
    """A single structured number pulled from a filing (e.g. "Revenue from
    operations = ₹128,260 crore for Q3 FY25, consolidated").

    Where a `Chunk` is a span of searchable *text*, a `FinancialFact` is one exact
    *value* with everything needed to cite and compare it. These feed the numeric
    lookup tool, which answers "what was X?" and "compare X across companies" with
    real figures instead of asking the model to read a number out of prose.

    - `metric` is the label as written in the filing; `canonical_metric` is the
      normalised name (e.g. "profit before tax") used for matching and comparison.
    - `value` is the number in its `unit` ("crore", "per share", or "" for a plain
      count/ratio); `display` is the pre-formatted string for showing to a reader.
    - `period_end` is the ISO end date (for picking the most recent period).
    """

    symbol: str
    company: str
    metric: str
    canonical_metric: str
    value: float
    display: str
    unit: str
    period: str
    period_end: Optional[str]
    basis: str  # "Standalone" | "Consolidated" | ""
    doc_type: str
    source_url: str
    filing_date: Optional[str]
