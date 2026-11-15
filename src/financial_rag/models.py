"""
Core data records shared across the system.

These are the small, plain objects that move between ingestion, retrieval, and
the agent: a `Passage` (raw text plus its metadata) and a `Chunk` (a retrievable,
citable piece of a document).
"""

from dataclasses import dataclass


@dataclass
class Passage:
    """A span of document text with its loose metadata, before it becomes a Chunk."""

    text: str
    meta: dict


@dataclass
class Chunk:
    """A retrievable piece of a document: its text, a human-readable citation, and
    metadata (symbol, section, page, source URL). `chunk_id` is a stable id derived
    from the text, so editing the text gives a new id."""

    chunk_id: str
    text: str
    citation: str
    metadata: dict
