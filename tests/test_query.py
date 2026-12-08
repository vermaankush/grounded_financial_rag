"""
Tests for the query-understanding layer (retrieval/query.py) and the numeric
density signal used for table-aware retrieval. All offline, all deterministic.
"""

from financial_rag.retrieval.index import numeric_density
from financial_rag.retrieval.query import (
    ConversationContext,
    detect_symbols,
    expand_query,
    is_comparison,
    numeric_intent,
)

KNOWN = ["RELIANCE", "TCS"]


def test_expand_query_adds_canonical_terms():
    out = expand_query("What was the PBT?").lower()
    assert "profit before tax" in out
    assert "pbt" in out  # original is preserved


def test_expand_query_noop_when_nothing_matches():
    q = "describe the governance structure"
    assert expand_query(q) == q


def test_detect_symbols_by_ticker_and_name():
    assert detect_symbols("compare RELIANCE and TCS", KNOWN) == ["RELIANCE", "TCS"]
    assert detect_symbols("how did reliance do?", KNOWN) == ["RELIANCE"]
    assert detect_symbols("tell me about the weather", KNOWN) == []


def test_detect_symbols_orders_by_position():
    assert detect_symbols("TCS versus RELIANCE", KNOWN) == ["TCS", "RELIANCE"]


def test_is_comparison():
    assert is_comparison("compare them", [])
    assert is_comparison("x", ["RELIANCE", "TCS"])        # 2+ symbols
    assert is_comparison("RELIANCE vs TCS", [])
    assert not is_comparison("what was revenue?", ["RELIANCE"])


def test_numeric_intent():
    assert numeric_intent("what was the revenue?")
    assert numeric_intent("how much profit did they make")
    assert not numeric_intent("summarise the business strategy")


def test_conversation_carries_symbol_forward():
    convo = ConversationContext()
    convo.note(symbols=["RELIANCE"], metric="revenue from operations")
    # A terse follow-up with no company but a follow-up cue -> reuse last company.
    effective, symbols = convo.resolve("what about finance costs?", KNOWN)
    assert symbols == ["RELIANCE"]


def test_conversation_carries_metric_forward():
    convo = ConversationContext()
    convo.note(symbols=["RELIANCE"], metric="profit before tax")
    # No metric words of its own -> append the last metric so retrieval has a target.
    effective, symbols = convo.resolve("and TCS?", KNOWN)
    assert "profit before tax" in effective.lower()
    assert symbols == ["TCS"]  # explicit company in the follow-up overrides


def test_conversation_reset_clears_state():
    convo = ConversationContext()
    convo.note(symbols=["TCS"], metric="revenue from operations")
    convo.reset()
    effective, symbols = convo.resolve("what about it?", KNOWN)
    assert symbols == []


def test_numeric_density_distinguishes_tables_from_prose():
    table = ("Revenue From Operations: ₹128,260.00 crore\n"
             "Finance Costs: ₹2,371.00 crore\n"
             "Profit Before Tax: ₹11,597.00 crore")
    prose = ("The company continued to invest in its retail and digital businesses "
             "during the year, expanding its footprint across the country.")
    assert numeric_density(table) > 0.8
    assert numeric_density(prose) < 0.3
    assert numeric_density("") == 0.0
