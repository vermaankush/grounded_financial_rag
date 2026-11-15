"""Unit tests for the faithfulness guardrail's parsing + abstention (no LLM/network)."""

from financial_rag.agent.guardrail import _parse_verdict, is_abstention


def test_is_abstention():
    assert is_abstention("I couldn't find this in the available filings.")
    assert is_abstention("That data is not available in the filings.")
    assert not is_abstention("Revenue from operations was ₹1,000 crore.")


def test_parse_clean_json():
    v = _parse_verdict('{"score": 5, "faithful": true, "reason": "all supported"}')
    assert v.score == 5 and v.faithful and v.reason == "all supported"


def test_parse_unfaithful_and_derived_flag():
    v = _parse_verdict('prefix {"score": 2, "reason": "figure not in context"} suffix')
    assert v.score == 2 and v.faithful is False          # faithful derived from score < 4


def test_parse_bare_digit_fallback():
    v = _parse_verdict("Score: 4 out of 5")
    assert v.score == 4 and v.faithful is True


def test_parse_unparseable_does_not_false_alarm():
    v = _parse_verdict("the verifier returned nothing useful")
    assert v.score is None and v.faithful is True        # don't flag when we can't verify
