"""
Tests for the structured numeric fact layer (retrieval/facts.py).

These run fully offline. Most use small hand-built chunks so they don't depend on
the committed corpus; a couple extra checks run against the real corpus when it's
present, to confirm end-to-end extraction keeps working.
"""

from pathlib import Path

import pytest

from financial_rag.ingestion.pipeline import DEFAULT_DATA_DIR
from financial_rag.models import Chunk
from financial_rag.retrieval.facts import (
    FinancialFactStore,
    canonical_metric,
    extract_facts_from_chunks,
)

CORPUS_EXISTS = (DEFAULT_DATA_DIR / "chunks.jsonl").exists()


def _results_chunk(symbol: str, basis: str, end: str, lines: list[str]) -> Chunk:
    """A fake financial_results chunk in the exact layout the pipeline writes."""
    header = f"{symbol} Ltd | {basis} Financial Results - Quarter ended {end} (Audited)"
    body = "\n".join(lines)
    return Chunk(
        chunk_id=f"{symbol}-{end}-{basis}",
        text=f"[{header}]\n{body}",
        citation="x",
        metadata={
            "symbol": symbol,
            "company": f"{symbol} Ltd",
            "doc_type": "financial_results",
            "title": f"{basis} Financial Results - Quarter ended {end} (Audited)",
            "period": f"quarter 2024-10-01 to {end}",
            "source_url": f"https://nseindia.com/{symbol}.xml",
            "filing_date": end,
        },
    )


@pytest.mark.parametrize("label,expected", [
    ("Revenue From Operations", "revenue from operations"),
    ("turnover", "revenue from operations"),
    ("PBT", "profit before tax"),
    ("Profit Before Tax", "profit before tax"),
    ("Finance Costs", "finance costs"),
    ("Employee Benefit Expense", "employee benefit expense"),
    ("Basic Earnings Loss Per Share From Continuing Operations", "earnings per share"),
    ("EPS", "earnings per share"),
    ("Other Income", "other income"),
    ("Depreciation Depletion And Amortisation Expense", "depreciation and amortisation"),
])
def test_canonical_metric(label, expected):
    assert canonical_metric(label) == expected


def test_extract_and_parse_values():
    chunk = _results_chunk("ACME", "Consolidated", "2024-12-31", [
        "Revenue From Operations: ₹1,000.50 crore",
        "Profit Before Tax: ₹200.00 crore",
        "Earnings Per Share: ₹12.34 per share",
        "Exceptional Items Before Tax: (50.00)",   # bracketed => negative
    ])
    facts = extract_facts_from_chunks([chunk])
    by_metric = {f.canonical_metric: f for f in facts}
    assert by_metric["revenue from operations"].value == pytest.approx(1000.5)
    assert by_metric["revenue from operations"].unit == "crore"
    assert by_metric["earnings per share"].unit == "per share"
    assert by_metric["profit before tax"].basis == "Consolidated"
    assert by_metric["exceptional items"].value == pytest.approx(-50.0)


def test_extract_skips_non_results_chunks():
    annual = Chunk("a1", "[Co | Annual Report]\nThe company grew revenue by 10%.",
                   "c", {"symbol": "ACME", "doc_type": "annual_report"})
    assert extract_facts_from_chunks([annual]) == []


def test_lookup_and_latest_only():
    store = FinancialFactStore.from_chunks([
        _results_chunk("ACME", "Consolidated", "2024-09-30", ["Revenue From Operations: ₹900.00 crore"]),
        _results_chunk("ACME", "Consolidated", "2024-12-31", ["Revenue From Operations: ₹1,000.00 crore"]),
    ])
    latest = store.lookup("revenue", symbols=["ACME"], latest_only=True)
    assert len(latest) == 1
    assert latest[0].value == pytest.approx(1000.0)  # newest period wins


def test_compare_uses_consistent_basis():
    store = FinancialFactStore.from_chunks([
        _results_chunk("AAA", "Consolidated", "2024-12-31", ["Profit Before Tax: ₹100.00 crore"]),
        _results_chunk("AAA", "Standalone", "2024-12-31", ["Profit Before Tax: ₹80.00 crore"]),
        _results_chunk("BBB", "Consolidated", "2024-12-31", ["Profit Before Tax: ₹60.00 crore"]),
        _results_chunk("BBB", "Standalone", "2024-12-31", ["Profit Before Tax: ₹55.00 crore"]),
    ])
    rows = store.compare("PBT", ["AAA", "BBB"])
    assert [f.symbol for f in rows] == ["AAA", "BBB"]      # input order preserved
    assert all(f.basis == "Consolidated" for f in rows)    # like-for-like basis
    assert rows[0].value == pytest.approx(100.0)


def test_lookup_unknown_metric_is_empty():
    store = FinancialFactStore.from_chunks([
        _results_chunk("ACME", "Consolidated", "2024-12-31", ["Revenue From Operations: ₹1.00 crore"]),
    ])
    assert store.lookup("nonexistent metric xyz", symbols=["ACME"]) == []


@pytest.mark.skipif(not CORPUS_EXISTS, reason="corpus not built")
def test_real_corpus_has_core_metrics():
    from financial_rag.ingestion.pipeline import load_chunks

    store = FinancialFactStore.from_chunks(load_chunks(DEFAULT_DATA_DIR))
    assert not store.is_empty
    metrics = store.metrics()
    assert "revenue from operations" in metrics
    assert "profit before tax" in metrics
    # Comparison returns at most one row per requested, present company.
    rows = store.compare("revenue", store.symbols()[:2])
    assert len(rows) == len(store.symbols()[:2])
