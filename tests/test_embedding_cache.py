"""Unit tests for the persistent embedding cache (numpy only, no model/network)."""

import numpy as np

from financial_rag.retrieval.embeddings import (
    embeddings_signature,
    load_cached_embeddings,
    save_cached_embeddings,
)


def test_signature_depends_on_model_and_chunks():
    a = embeddings_signature("model-x", ["c1", "c2"])
    assert a == embeddings_signature("model-x", ["c1", "c2"])      # stable
    assert a != embeddings_signature("model-y", ["c1", "c2"])      # model matters
    assert a != embeddings_signature("model-x", ["c2", "c1"])      # order matters
    assert a != embeddings_signature("model-x", ["c1"])            # membership matters


def test_cache_roundtrip_and_signature_guard(tmp_path):
    path = tmp_path / ".embeddings.npz"
    matrix = np.random.rand(5, 8).astype(np.float32)
    sig = embeddings_signature("m", ["a", "b", "c", "d", "e"])

    assert load_cached_embeddings(path, sig) is None               # nothing cached yet
    save_cached_embeddings(path, sig, matrix)

    loaded = load_cached_embeddings(path, sig)
    assert loaded is not None and np.array_equal(loaded, matrix)    # exact round-trip
    assert load_cached_embeddings(path, "different-signature") is None  # stale -> miss
