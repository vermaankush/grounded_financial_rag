"""
Corpus CLI: fetch filings from NSE and (optionally) test retrieval.

Run:
    finrag-ingest --symbols RELIANCE --max-reports 1 --max-filings 4
    python -m financial_rag.cli.ingest --skip-fetch --query "operating revenue"

Pipeline
  1. Fetch   - Annual report PDFs + quarterly financial results (XBRL) from NSE.
  2. Extract - Keep only financially relevant pages/facts; strip boilerplate.
  3. Chunk   - Overlapping, searchable chunks, each with citation metadata.

For conversational, citation-grounded Q&A, use `finrag-chat` instead.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from financial_rag.ingestion.pipeline import DEFAULT_DATA_DIR, build_corpus
from financial_rag.knowledge_base import FinancialKnowledgeBase


def main() -> None:
    """
    Build the searchable corpus: read command-line options, fetch and chunk the
    chosen companies' NSE filings (unless --skip-fetch), and, if a --query is
    given, print the top retrieval hits so you can sanity-check the search.
    """
    load_dotenv()
    parser = argparse.ArgumentParser(description="Build a cited RAG corpus from NSE financial data.")
    parser.add_argument("--symbols", nargs="+", default=["RELIANCE"])
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-reports", type=int, default=1, help="Latest N annual reports per company")
    parser.add_argument("--max-filings", type=int, default=4, help="Latest N quarterly result filings per company")
    parser.add_argument("--skip-fetch", action="store_true", help="Reuse existing chunks.jsonl")
    parser.add_argument("--query", help="Optional question to test retrieval")
    parser.add_argument("--no-embeddings", action="store_true",
                        help="Use BM25 only for --query (skips loading the embedding model)")
    args = parser.parse_args()

    if not args.skip_fetch:
        build_corpus(args.symbols, args.out, args.max_reports, args.max_filings)

    if args.query:
        # Dense embeddings are loaded lazily so plain fetch runs stay lightweight.
        embed_fn = None
        if not args.no_embeddings:
            from financial_rag.retrieval.embeddings import load_embed_fn
            embed_fn = load_embed_fn()

        kb = FinancialKnowledgeBase(data_dir=args.out, embed_fn=embed_fn)
        if kb.is_empty:
            print(f"No chunks found in {args.out}. Run without --skip-fetch first.")
            return

        for score, chunk in kb.retrieve(args.query, top_k=3):
            print(f"\nRRF Score: {score:.4f} | Citation: {chunk.citation}")
            print(chunk.text[:250])


if __name__ == "__main__":
    main()
