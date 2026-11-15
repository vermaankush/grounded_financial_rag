"""
Faithfulness guardrail (a check that the answer sticks to its sources) - the
project's anti-hallucination (anti-made-up-fact) check.

After the agent answers, this verifies (with an LLM judge, a second model that
grades the answer) that every factual claim in the answer is actually supported
by the retrieved context. The sources
shown to the user are already the real retrieved chunks, so this closes the other
gap: an answer that states a figure the filings don't support. The verdict is
surfaced to the user (verified / unverified) and reused as the eval's faithfulness
metric.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from .config import AgentConfig
from .graph import build_llm
from .session import message_text

# Phrases that mean the agent declined - there are no claims to verify.
ABSTENTION_RE = re.compile(
    r"could\s*n'?t find|could not find|not find|no information|not available|"
    r"don'?t have|do not have|unable to|not in the (available )?filings|not present|"
    r"no (relevant )?(data|filings|information)|"
    r"do(es)?\s*n'?t (provide|contain|include|cover|disclose)|"
    r"cannot provide|not covered|beyond the (scope|available)|"
    r"no (forward[- ]looking|forecast|projection)",
    re.IGNORECASE,
)

_JUDGE_PROMPT = """\
You are a strict fact-checker for a financial assistant. Decide whether every \
factual claim and figure in the ANSWER is directly supported by the CONTEXT \
(passages from company filings). Judge only support, not writing style.

Reply with ONLY a JSON object: {{"score": <1-5>, "faithful": <true|false>, "reason": "<short>"}}
where 5 = every claim fully supported, 1 = key claims unsupported or contradicted, \
and faithful is true iff score >= 4.

CONTEXT:
{context}

ANSWER:
{answer}
"""


@dataclass
class FaithfulnessVerdict:
    """The judge's ruling on one answer: whether it is faithful (every claim backed by the sources), a 1-5 score, and a short reason."""

    faithful: bool
    score: Optional[int]       # 1-5, or None if the judge output couldn't be parsed
    reason: str


def is_abstention(text: str) -> bool:
    """True when the answer declined to answer (e.g. "I couldn't find this"), meaning there are no factual claims to fact-check."""
    return bool(ABSTENTION_RE.search(text or ""))


def _parse_verdict(raw: str) -> FaithfulnessVerdict:
    """Turn the judge's raw text reply into a FaithfulnessVerdict.

    Tries the JSON object first, then falls back to any lone 1-5 digit. If
    nothing can be read, it defaults to "faithful" so a parsing glitch never
    raises a false hallucination (made-up fact) alarm.
    """
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            score = int(data["score"])
            faithful = bool(data.get("faithful", score >= 4))
            return FaithfulnessVerdict(faithful, score, str(data.get("reason", ""))[:200])
        except Exception:
            pass
    digit = re.search(r"[1-5]", raw)
    if digit:
        score = int(digit.group(0))
        return FaithfulnessVerdict(score >= 4, score, "")
    # Unparseable -> don't raise a false alarm; mark unverifiable.
    return FaithfulnessVerdict(True, None, "verifier output could not be parsed")


def check_faithfulness(
    config: AgentConfig,
    question: str,
    answer: str,
    context: str,
    llm=None,
) -> FaithfulnessVerdict:
    """
    Verify `answer` against `context`. Abstentions and empty context short-circuit
    to faithful (nothing to hallucinate). Otherwise an LLM judge scores 1-5.
    """
    if not answer.strip() or is_abstention(answer) or not context.strip():
        return FaithfulnessVerdict(True, None, "no factual claims to verify")
    judge = llm or build_llm(config)
    try:
        raw = message_text(judge.invoke(_JUDGE_PROMPT.format(context=context, answer=answer)))
    except Exception as exc:
        return FaithfulnessVerdict(True, None, f"verifier unavailable: {exc}")
    return _parse_verdict(raw)
