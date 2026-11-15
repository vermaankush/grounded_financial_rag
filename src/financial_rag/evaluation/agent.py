"""
Agent evaluation: does the agent answer faithfully, stay grounded, and refuse to guess?

For each question the agent is run end to end, then graded on:
  - retrieval_rate       : answerable questions where the agent retrieved sources
  - keyword_accuracy     : answerable answers containing the expected fact term
  - answer_correct       : grounded in retrieval AND on-topic (both of the above)
  - abstention_accuracy  : unanswerable questions the agent correctly declines
  - hallucination_rate   : unanswerable questions it answered anyway (lower = better)
  - mean_faithfulness    : optional LLM-as-judge groundedness score (--judge)

Reuses the runtime faithfulness guardrail (`agent.guardrail`) so the eval scores the
exact check that protects users. Requires a Gemini API key (answers are live).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from ..agent.config import AgentConfig
from ..agent.graph import build_agent
from ..agent.guardrail import check_faithfulness, is_abstention
from ..agent.session import answer_and_sources
from .dataset import EvalQuery


@dataclass
class AgentGrade:
    """The report card for the agent's answer to a single question: what it said and whether it was grounded, on-topic, abstained, and ultimately correct."""
    id: str
    answerable: bool
    answer: str
    grounded: bool          # the agent actually retrieved sources for this turn
    keyword_hit: bool
    abstained: bool
    correct: bool
    faithfulness: Optional[int] = None


@dataclass
class AgentSummary:
    """The overall scoreboard across all graded questions: how many were run and the averaged metrics."""
    n: int
    metrics: dict[str, float] = field(default_factory=dict)


def _grade(query: EvalQuery, answer: str, grounded: bool) -> AgentGrade:
    """Score one answer. For answerable questions "correct" means it used sources and
    mentioned the expected fact; for unanswerable ones "correct" means it declined (abstained)."""
    low = answer.lower()
    abstained = is_abstention(answer)
    keyword_hit = any(kw.lower() in low for kw in query.expected_keywords)

    if query.answerable:
        correct = grounded and keyword_hit   # retrieved sources AND states the figure
    else:
        correct = abstained                  # correct behaviour is to decline

    return AgentGrade(
        id=query.id,
        answerable=query.answerable,
        answer=answer,
        grounded=grounded,
        keyword_hit=keyword_hit,
        abstained=abstained,
        correct=correct,
    )


def run_agent_eval(
    queries: list[EvalQuery],
    config: Optional[AgentConfig] = None,
    judge: bool = False,
    limit: Optional[int] = None,
    agent=None,
    max_workers: int = 4,
) -> tuple[list[AgentGrade], AgentSummary]:
    """
    Run every question through the live agent, grade each answer, and return the
    per-question grades plus the averaged summary. Questions run concurrently
    (they're independent and mostly waiting on the LLM); set --judge to also ask
    an LLM judge to score faithfulness (how well the answer sticks to its sources).
    """
    config = config or AgentConfig()
    if agent is None:
        agent, _ = build_agent(config)

    qs = queries[:limit] if limit else list(queries)

    def grade_one(q: EvalQuery) -> AgentGrade:
        answer, context_blocks = answer_and_sources(agent, q.question, f"eval-{q.id}")
        grade = _grade(q, answer, grounded=bool(context_blocks))
        if judge and q.answerable and answer:
            verdict = check_faithfulness(config, q.question, answer, "\n\n".join(context_blocks))
            grade.faithfulness = verdict.score
        return grade

    # Each question is independent and dominated by LLM latency, so run them
    # concurrently; ThreadPoolExecutor.map preserves input order. Lower max_workers
    # (RAG_EVAL_WORKERS) if you hit API rate limits.
    workers = max(1, min(max_workers, len(qs)))
    if workers == 1:
        grades = [grade_one(q) for q in qs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            grades = list(ex.map(grade_one, qs))

    return grades, _summarize(grades)


def _summarize(grades: list[AgentGrade]) -> AgentSummary:
    """Turn the list of per-question grades into averaged metrics (overall accuracy,
    retrieval and keyword rates, abstention accuracy, hallucination rate, and mean judge score)."""
    answerable = [g for g in grades if g.answerable]
    unanswerable = [g for g in grades if not g.answerable]

    def rate(items, pred) -> float:
        return sum(1 for g in items if pred(g)) / len(items) if items else 0.0

    m: dict[str, float] = {
        "overall_accuracy": rate(grades, lambda g: g.correct),
        "retrieval_rate": rate(answerable, lambda g: g.grounded),
        "keyword_accuracy": rate(answerable, lambda g: g.keyword_hit),
        "answer_correct": rate(answerable, lambda g: g.correct),
        "abstention_accuracy": rate(unanswerable, lambda g: g.abstained),
        "hallucination_rate": rate(unanswerable, lambda g: not g.abstained),
    }
    judged = [g.faithfulness for g in grades if g.faithfulness is not None]
    if judged:
        m["mean_faithfulness(1-5)"] = sum(judged) / len(judged)

    return AgentSummary(n=len(grades), metrics=m)


def format_summary(summary: AgentSummary) -> str:
    """Render the summary metrics as a simple aligned block of text for the console."""
    lines = [f"Agent evaluation over {summary.n} questions:"]
    for name, value in summary.metrics.items():
        lines.append(f"  {name:<24} {value:.3f}")
    return "\n".join(lines)
