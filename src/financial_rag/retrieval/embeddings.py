"""
Dense-embedding backend for hybrid retrieval.

Kept separate so the heavy `sentence-transformers` import and model download only
happen when embeddings are actually requested (BM25-only callers pay nothing).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Optional

import numpy as np

# Small, fast, strong English retrieval model. Downloaded & cached on first use.
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def load_embed_fn(model_name: str = DEFAULT_EMBED_MODEL) -> Callable[[list[str]], list[list[float]]]:
    """
    Load a SentenceTransformer and return an `embed_fn(texts) -> list[vectors]`
    compatible with `FinancialRetriever(embed_fn=...)`. Vectors are L2-normalised
    so the retriever's cosine similarity is a plain dot product.
    """
    from sentence_transformers import SentenceTransformer  # local import: heavy

    model = SentenceTransformer(model_name)

    def embed_fn(texts: list[str]) -> list[list[float]]:
        """Turn a batch of texts into a batch of normalised embedding vectors."""
        if not texts:
            return []
        return model.encode(texts, normalize_embeddings=True).tolist()

    return embed_fn


# --------------------------------------------------------------------------- #
# Persistent embedding cache
#
# Embedding the whole corpus on every startup/ingest is wasted work when neither
# the model nor the chunks changed. We key a cached matrix by a signature over
# (model id + ordered chunk ids). Chunk ids are a SHA1 of the chunk body, so any
# text change already changes the id - the signature catches add/remove/reorder/edit.
# --------------------------------------------------------------------------- #

def embeddings_signature(model_id: str, chunk_ids: list[str]) -> str:
    """Stable fingerprint of (embedding model, corpus) for cache validation."""
    h = hashlib.sha1(model_id.encode("utf-8"))
    for cid in chunk_ids:
        h.update(b"\x00")
        h.update(cid.encode("utf-8"))
    return h.hexdigest()


def load_cached_embeddings(path: Path, signature: str) -> Optional[np.ndarray]:
    """Return the cached matrix iff its stored signature matches; else None."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["signature"]) == signature:
                return data["embeddings"]
    except Exception:
        return None  # missing / corrupt / stale cache -> recompute
    return None


def save_cached_embeddings(path: Path, signature: str, matrix: np.ndarray) -> None:
    """Persist the embedding matrix with its signature (best-effort)."""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, signature=np.array(signature), embeddings=matrix)
    except Exception:
        pass  # caching is an optimisation; never fail the caller over it
