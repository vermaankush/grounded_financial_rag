"""
pgvector-backed vector store - an optional, production-grade dense-retrieval backend.

The in-memory numpy matrix is great to a few thousand chunks and needs zero setup,
so it stays the default. When `DATABASE_URL` is configured and the backend is set to
"pgvector", dense search instead runs an ANN query in Postgres via the `vector`
extension, while BM25 and the reranker stay in-process. This is the path that scales
to large corpora and lets the corpus be inspected/queried directly in pgAdmin.

Setup/load is done once with `finrag-index-pg`; retrieval then queries this store.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..models import Chunk

TABLE = "financial_chunks"


class PgVectorStore:
    """Stores chunk embeddings + metadata in Postgres and does cosine ANN search."""

    def __init__(self, dsn: str, table: str = TABLE):
        """Remember how to reach Postgres (`dsn` connection string) and which table to
        use. Nothing connects yet; each method opens a connection when it runs."""
        if not dsn:
            raise ValueError("PgVectorStore needs a connection string (set DATABASE_URL).")
        self.dsn = dsn
        self.table = table

    def _connect(self):
        """Open a Postgres connection with pgvector registered, so numpy vectors can
        be sent and received directly as the `vector` column type."""
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.dsn)
        register_vector(conn)  # lets us pass/receive numpy vectors directly
        return conn

    # ------------------------------------------------------------- schema --
    def setup(self, dim: int) -> None:
        """Enable the extension and create the table + cosine HNSW index (idempotent)."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    chunk_id  text PRIMARY KEY,
                    symbol    text,
                    citation  text,
                    content   text,
                    metadata  jsonb,
                    embedding vector({dim})
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_embedding_idx "
                f"ON {self.table} USING hnsw (embedding vector_cosine_ops)"
            )
            cur.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_symbol_idx ON {self.table} (symbol)")
            conn.commit()

    def recreate(self, dim: int) -> None:
        """Drop and rebuild the table (e.g. after the corpus or model changed)."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {self.table}")
            conn.commit()
        self.setup(dim)

    # -------------------------------------------------------------- write --
    def upsert(self, chunks: List[Chunk], embeddings: np.ndarray) -> int:
        """Insert or update one row per chunk. Returns the number of rows written."""
        import json

        rows = [
            (c.chunk_id, c.metadata.get("symbol"), c.citation, c.text,
             json.dumps(c.metadata), emb)
            for c, emb in zip(chunks, embeddings)
        ]
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {self.table} (chunk_id, symbol, citation, content, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    symbol = EXCLUDED.symbol, citation = EXCLUDED.citation,
                    content = EXCLUDED.content, metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def count(self) -> int:
        """Return how many chunk rows are stored in the table."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {self.table}")
            return cur.fetchone()[0]

    def load_chunks(self) -> List[Chunk]:
        """Reconstruct Chunk objects from the table (Postgres as source of truth)."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT chunk_id, content, citation, metadata FROM {self.table}")
            return [
                Chunk(chunk_id=cid, text=content, citation=citation, metadata=metadata)
                for cid, content, citation, metadata in cur.fetchall()
            ]

    # --------------------------------------------------------------- read --
    def search(self, query_embedding, top_k: int) -> List[Tuple[str, float]]:
        """Return the top-k [(chunk_id, cosine_distance)] nearest the query vector."""
        vec = np.asarray(query_embedding, dtype=np.float32)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT chunk_id, embedding <=> %s AS distance "
                f"FROM {self.table} ORDER BY embedding <=> %s LIMIT %s",
                (vec, vec, top_k),
            )
            return [(row[0], float(row[1])) for row in cur.fetchall()]


def make_vector_store(dsn: Optional[str], table: str = TABLE) -> Optional[PgVectorStore]:
    """Return a store if a DSN is given, else None (keeps callers simple)."""
    return PgVectorStore(dsn, table=table) if dsn else None
