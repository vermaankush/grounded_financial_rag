"""
Offline evaluation CLI: `finrag-eval`.

    finrag-eval                      # retrieval metrics (no API key)
    finrag-eval --mode agent         # agent answer grading (needs GEMINI_API_KEY)
    finrag-eval --mode all --judge   # both, with LLM-as-judge faithfulness
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

from ..ingestion.pipeline import DEFAULT_DATA_DIR, load_chunks
from .dataset import DEFAULT_EVAL_PATH, load_eval_queries


def _run_retrieval(args, queries) -> None:
    """Load the corpus, score the three search setups (BM25, hybrid, hybrid+reranker), and print the results table. No API key needed."""
    from ..knowledge_base import EMBED_CACHE_FILENAME
    from ..retrieval.embeddings import DEFAULT_EMBED_MODEL, load_embed_fn
    from .retrieval import evaluate_retrieval, format_table

    chunks = load_chunks(DEFAULT_DATA_DIR)
    if not chunks:
        print(f"No corpus found in {DEFAULT_DATA_DIR}. Run finrag-ingest first.", file=sys.stderr)
        sys.exit(1)

    embed_fn = None if args.no_embeddings else load_embed_fn()
    if embed_fn is None:
        print("(embeddings disabled: evaluating BM25 only)")

    print(f"\n=== Retrieval evaluation (k={args.k}, candidate_k={args.candidate_k}) ===")
    results = evaluate_retrieval(
        chunks, queries,
        embed_fn=embed_fn,
        k=args.k,
        candidate_k=args.candidate_k,
        use_reranker=not args.no_rerank,
        embed_cache_path=(DEFAULT_DATA_DIR / EMBED_CACHE_FILENAME),
        embed_model_id=DEFAULT_EMBED_MODEL,
    )
    print(format_table(results))
    print("\nHigher is better across all metrics. The Reranker row should lift "
          "MRR / nDCG by promoting the most relevant chunk toward rank 1.")


def _run_agent(args, queries) -> None:
    """Run every question through the live agent, print a PASS/FAIL line per question, and print the averaged summary. Needs a Gemini API key."""
    from ..agent.config import AgentConfig
    from .agent import format_summary, run_agent_eval

    config = AgentConfig()
    if not config.api_key:
        print("Agent eval needs GEMINI_API_KEY (set it in your environment or .env).",
              file=sys.stderr)
        sys.exit(1)

    print(f"\n=== Agent evaluation (model={config.model}, judge={args.judge}, workers={args.workers}) ===")
    print("Running questions through the agent (live LLM calls, concurrent)...")
    grades, summary = run_agent_eval(
        queries, config=config, judge=args.judge, limit=args.limit, max_workers=args.workers
    )

    for g in grades:
        verdict = "PASS" if g.correct else "FAIL"
        extra = f" faithfulness={g.faithfulness}" if g.faithfulness is not None else ""
        print(f"  [{verdict}] {g.id} (answerable={g.answerable}, grounded={g.grounded}, "
              f"keyword={g.keyword_hit}, abstained={g.abstained}){extra}")
    print()
    print(format_summary(summary))


def main() -> None:
    """Entry point for `finrag-eval`: parse options, load the question set, and run the retrieval eval, the agent eval, or both depending on --mode."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Offline evaluation for the financial RAG system.")
    parser.add_argument("--mode", choices=["retrieval", "agent", "all"], default="retrieval")
    parser.add_argument("--dataset", default=str(DEFAULT_EVAL_PATH), help="Path to eval questions JSONL")
    parser.add_argument("--k", type=int, default=4, help="Cut-off k for ranking metrics")
    parser.add_argument("--candidate-k", type=int, default=20, help="First-stage candidate pool size")
    parser.add_argument("--no-embeddings", action="store_true", help="Retrieval eval: BM25 only")
    parser.add_argument("--no-rerank", action="store_true", help="Retrieval eval: skip reranker config")
    parser.add_argument("--judge", action="store_true", help="Agent eval: add LLM-as-judge faithfulness")
    parser.add_argument("--limit", type=int, default=None, help="Agent eval: cap number of questions")
    parser.add_argument("--workers", type=int, default=int(os.getenv("RAG_EVAL_WORKERS", "4")),
                        help="Agent eval: concurrent questions (lower if rate-limited)")
    args = parser.parse_args()

    queries = load_eval_queries(args.dataset)

    if args.mode in ("retrieval", "all"):
        _run_retrieval(args, queries)
    if args.mode in ("agent", "all"):
        _run_agent(args, queries)


if __name__ == "__main__":
    main()
