"""
Evaluation dataset: questions with weak relevance labels.

Rather than hand-labelling gold chunk ids (brittle as the corpus changes), each
question carries `expected_keywords`. A chunk counts as relevant if its text
contains those keywords - a weak-supervision signal that stays valid as filings
are re-ingested, and doubles as the answer-content check for the agent eval.

`answerable=False` questions are about companies NOT in the corpus; the correct
behaviour is to abstain, so they measure hallucination resistance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from ..ingestion.pipeline import DEFAULT_DATA_DIR
from ..models import Chunk

DEFAULT_EVAL_PATH = DEFAULT_DATA_DIR / "eval" / "questions.jsonl"


@dataclass
class EvalQuery:
    """One test question for the eval, with the keywords a correct answer should
    mention and whether the corpus can actually answer it (answerable=False means
    the right move is to abstain, i.e. decline to answer)."""
    id: str
    question: str
    answerable: bool
    expected_keywords: list[str] = field(default_factory=list)
    symbol: Optional[str] = None

    def relevant_chunk_ids(self, chunks: Iterable[Chunk]) -> set[str]:
        """Weak relevance: a chunk is relevant if it contains every expected keyword."""
        if not self.answerable or not self.expected_keywords:
            return set()
        keywords = [k.lower() for k in self.expected_keywords]
        relevant = set()
        for c in chunks:
            if self.symbol and c.metadata.get("symbol") != self.symbol:
                continue
            body = c.text.lower()
            if all(kw in body for kw in keywords):
                relevant.add(c.chunk_id)
        return relevant


def load_eval_queries(path: Path | str = DEFAULT_EVAL_PATH) -> list[EvalQuery]:
    """Load eval questions from a JSONL file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Eval dataset not found at {path}. Expected a JSONL file of questions."
        )
    queries = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            queries.append(EvalQuery(**json.loads(line)))
    return queries
