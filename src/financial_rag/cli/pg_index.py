"""
Create the pgvector store and load the corpus embeddings into Postgres.

Run once (and after re-ingesting) :
    finrag-index-pg               # create table + upsert all chunks
    finrag-index-pg --recreate    # drop and rebuild the table first

Needs DATABASE_URL in your environment / .env, and the pgvector extension installed
on the Postgres server. Reuses the on-disk embedding cache so loading is fast.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from dotenv import load_dotenv

from ..agent.config import AgentConfig
from ..ingestion.pipeline import load_chunks
from ..knowledge_base import EMBED_CACHE_FILENAME
from ..retrieval.embeddings import (
    DEFAULT_EMBED_MODEL,
    embeddings_signature,
    load_cached_embeddings,
    load_embed_fn,
    save_cached_embeddings,
)
from ..retrieval.index import _normalize_rows, extract_header_and_body
from ..retrieval.pgvector_store import PgVectorStore


def _embeddings_for(chunks, data_dir) -> np.ndarray:
    """Get the embedding matrix (each chunk turned into a vector of numbers for similarity search): reuse the on-disk cache if present, otherwise compute it once and save it."""
    signature = embeddings_signature(DEFAULT_EMBED_MODEL, [c.chunk_id for c in chunks])
    cache_path = data_dir / EMBED_CACHE_FILENAME
    cached = load_cached_embeddings(cache_path, signature)
    if cached is not None:
        return cached
    print(f"Embedding {len(chunks)} chunks (first run; will be cached)...")
    bodies = [extract_header_and_body(c.text)[1] for c in chunks]
    matrix = _normalize_rows(np.asarray(load_embed_fn()(bodies), dtype=np.float32))
    save_cached_embeddings(cache_path, signature, matrix)
    return matrix


def main() -> None:
    """
    Set up the pgvector table (a Postgres table that stores embedding vectors) and
    load every corpus chunk plus its embedding into it, so the agent can run dense
    similarity search in the database. Use --recreate to drop and rebuild first.
    """
    load_dotenv()
    parser = argparse.ArgumentParser(description="Create + load the pgvector store from the corpus.")
    parser.add_argument("--recreate", action="store_true", help="Drop and rebuild the table first")
    args = parser.parse_args()

    config = AgentConfig()
    if not config.database_url:
        print("DATABASE_URL is not set. Add it to your .env, e.g.\n"
              "  DATABASE_URL=postgresql://postgres:<password>@localhost:5432/finrag-DB-data",
              file=sys.stderr)
        sys.exit(1)

    chunks = load_chunks(config.data_dir)
    if not chunks:
        print(f"No corpus found in {config.data_dir}. Run finrag-ingest first.", file=sys.stderr)
        sys.exit(1)

    embeddings = _embeddings_for(chunks, config.data_dir)
    dim = int(embeddings.shape[1])
    store = PgVectorStore(config.database_url)

    try:
        store.recreate(dim) if args.recreate else store.setup(dim)
    except Exception as exc:
        print(f"Could not set up the pgvector table: {exc}\n\n"
              "If this mentions the 'vector' extension, pgvector isn't installed on the "
              "Postgres server yet. Install it, then re-run finrag-index-pg.", file=sys.stderr)
        sys.exit(1)

    written = store.upsert(chunks, embeddings)
    print(f"Loaded {written} chunks into pgvector (table has {store.count()} rows).")
    print("Set RAG_VECTOR_BACKEND=pgvector in .env to have the agent use it for dense search.")


if __name__ == "__main__":
    main()
