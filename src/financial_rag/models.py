from dataclasses import dataclass


@dataclass
class Passage:
    text: str
    meta: dict


@dataclass
class Chunk:
    chunk_id: str
    text: str
    citation: str
    metadata: dict
