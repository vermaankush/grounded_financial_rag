import hashlib
import re

#local imports
from ..models import Chunk, Passage


# --------------------------------------------------------------------------- #
# 3. CHUNK (with citations)
# --------------------------------------------------------------------------- #



SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[\"'])")
MIN_CHUNK_WORDS = 15


def _units(text: str, max_words: int) -> list[tuple[str, bool]]:
    """Split into (sentence_or_row, starts_new_paragraph) units no longer than max_words."""
    units = []
    for para in filter(None, (p.strip() for p in text.split("\n"))):
        first = True
        for sent in SENTENCE_SPLIT.split(para):
            words = sent.split()
            for i in range(0, len(words), max_words):
                units.append((" ".join(words[i:i + max_words]), first))
                first = False
    return units


def _pack(units: list[tuple[str, bool]], max_words: int, overlap_words: int) -> list[str]:
    def join(parts):
        return "".join((("\n" if new_para else " ") if i else "") + t for i, (t, new_para) in enumerate(parts))

    chunks, current, count = [], [], 0
    for unit in units:
        n = len(unit[0].split())
        if current and count + n > max_words:
            chunks.append(join(current))
            tail, tail_count = [], 0
            for prev in reversed(current):
                w = len(prev[0].split())
                if tail_count + w > overlap_words:
                    break
                tail.insert(0, prev)
                tail_count += w
            current, count = tail, tail_count
        current.append(unit)
        count += n
    if current:
        chunks.append(join(current))
    return chunks


def _citation(meta: dict) -> str:
    if meta["doc_type"] == "annual_report":
        return (f"{meta['company']}, {meta['title']}, {meta['section']}, page {meta['page']} "
                f"- {meta['source_url']}#page={meta['page']}")
    return f"{meta['company']}, {meta['title']}, filed {meta['filing_date']} - {meta['source_url']}"


def chunk_passages(passages: list[Passage], max_words: int = 250, overlap_words: int = 40) -> list[Chunk]:
    chunks, seen = [], set()
    for p in passages:
        m = p.meta
        header = " | ".join(str(x) for x in (
            m["company"], m["title"], m.get("section"), f"p. {m['page']}" if m.get("page") else None
        ) if x)
        for body in _pack(_units(p.text, max_words), max_words, overlap_words):
            if len(body.split()) < MIN_CHUNK_WORDS:
                continue
            key = hashlib.sha1(re.sub(r"\s+", " ", body.lower()).encode()).hexdigest()
            if key in seen:  # drop duplicate content (repeated tables/disclosures)
                continue
            seen.add(key)
            chunks.append(Chunk(
                chunk_id=f"{m['symbol']}-{key[:12]}",
                text=f"[{header}]\n{body}",  # header improves retrieval on company/section
                citation=_citation(m),
                metadata=m,
            ))
    return chunks
