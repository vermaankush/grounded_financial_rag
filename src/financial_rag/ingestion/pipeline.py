"""Tie the whole ingestion flow together: fetch a company's filings from NSE, run
them through the PDF and XBRL parsers into passages, chunk them, and save the
results to a chunks.jsonl file that the rest of the system reads from."""

import json
from dataclasses import asdict
from pathlib import Path
from xml.etree.ElementTree import ParseError
import requests

#local imports
from .client import NSEClient
from .chunking import chunk_passages
from ..models import Chunk, Passage
from .parsers.pdf import extract_pdf_pages, extract_relevant_pages, _pdf_bytes
from .parsers.xbrl import _fmt_value, _period_label, parse_xbrl_facts

# Single source of truth for where the corpus lives. Entry points (CLI, MCP
# server, agent) all default here so retrieval reads the same chunks.jsonl that
# build_corpus / ingest_company_symbol write. Relative to the repo root; override
# with the RAG_DATA_DIR environment variable.
DEFAULT_DATA_DIR = Path("data")


def _to_int(value) -> int:
    """Safely convert a value to an int, returning 0 if it isn't a plain number.
    Used to sort reports by year without crashing on missing/odd values."""
    return int(value) if str(value).isdigit() else 0


def _write_facts(out_dir: Path) -> int:
    """Rebuild the structured-fact table (`facts.jsonl`) from the current corpus.

    Facts are derived from the chunks we just wrote (the quarterly-results rows), so
    this always mirrors `chunks.jsonl`. Imported lazily to keep ingestion startup
    from pulling in the whole retrieval package. Returns the number of facts written.
    """
    # Lazy import: avoids coupling module import to the retrieval package.
    from ..retrieval.facts import extract_facts_from_chunks, save_facts

    chunk_file = out_dir / "chunks.jsonl"
    if not chunk_file.exists():
        return 0
    facts = extract_facts_from_chunks(load_chunks(out_dir))
    save_facts(out_dir / "facts.jsonl", facts)
    print(f"Wrote {len(facts)} structured facts to {out_dir / 'facts.jsonl'}")
    return len(facts)


def annual_report_passages(client: NSEClient, symbol: str, max_reports: int) -> list[Passage]:
    """Download a company's most recent annual reports, extract their financially
    relevant pages, and return them as Passage objects (a block of text plus its
    source metadata). Only the newest `max_reports` reports are fetched."""
    reports = [r for r in client.annual_reports(symbol) if str(r.get("fileName", "")).startswith("https")]
    reports.sort(key=lambda r: _to_int(r.get("toYr")), reverse=True)
    passages = []
    for rep in reports[:max_reports]:
        url = rep["fileName"]
        company = rep.get("companyName") or symbol
        fy = f"FY {rep.get('fromYr')}-{str(rep.get('toYr'))[-2:]}"
        title = f"Annual Report {fy}"
        print(f"[{symbol}] Downloading {title}: {url}")
        raw_pages = extract_pdf_pages(_pdf_bytes(client.download(url)))
        kept = extract_relevant_pages(raw_pages)
        print(f"[{symbol}] Kept {len(kept)}/{len(raw_pages)} pages as financially relevant")
        for page_no, section, text in kept:
            passages.append(Passage(text, {
                "symbol": symbol, "company": company, "doc_type": "annual_report",
                "title": title, "period": fy, "section": section, "page": page_no,
                "source_url": url, "filing_date": rep.get("broadcast_dttm"),
            }))
    return passages


def financial_results_passages(client: NSEClient, symbol: str, max_filings: int) -> list[Passage]:
    """Download a company's recent quarterly results (XBRL filings), extract the
    headline numbers for each reporting period, and turn them into readable
    Passage objects. Skips filings that fail to download or parse, and avoids
    writing the year-to-date period twice when it equals the current quarter."""
    filings = [f for f in client.financial_results(symbol) if str(f.get("xbrl", "")).startswith("https")]
    passages = []
    for filing in filings[:max_filings]:
        company = filing.get("companyName") or symbol
        consolidated = str(filing.get("consolidated", "")).lower()
        basis = "Consolidated" if consolidated.startswith("consol") else "Standalone"
        audited = filing.get("audited") or "Unaudited"
        try:
            facts = parse_xbrl_facts(client.download(filing["xbrl"]))
        except (requests.RequestException, ValueError, ParseError) as exc:
            print(f"[{symbol}] Skipping XBRL {filing['xbrl']}: {exc}")
            continue

        current = facts.get("current", {}).get("values")
        for group, entry in facts.items():
            values, start, end = entry["values"], entry["start"], entry["end"]
            # YTD equals the current period for Q1 filings - skip the duplicate.
            if not values or (group == "ytd" and values == current):
                continue
            if group == "ytd":
                label, span = "Year-to-date", f"financial year-to-date ended {end}"
            else:
                label = _period_label(start, end)
                span = f"{label.lower()} {start} to {end}" if label != "As at" else f"as at {end}"
            title = f"{basis} Financial Results - {label} ended {end} ({audited})"
            lines = [f"{company} {basis.lower()} financial results ({audited.lower()}) for {span}:"]
            lines += [f"{k}: {_fmt_value(v, u)}" for k, (v, u) in values.items()]
            passages.append(Passage("\n".join(lines), {
                "symbol": symbol, "company": company, "doc_type": "financial_results",
                "title": title, "period": span, "section": None, "page": None,
                "source_url": filing["xbrl"], "filing_date": filing.get("filingDate"),
            }))
    print(f"[{symbol}] Extracted {len(passages)} financial-results passages")
    return passages



# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def build_corpus(symbols: list[str], out_dir: Path, max_reports: int, max_filings: int) -> list[Chunk]:
    """Build the whole corpus from scratch for a list of companies: fetch annual
    reports and financial results for each, chunk everything, and write the chunks
    to `out_dir/chunks.jsonl` (overwriting any existing file). Returns the chunks."""
    client = NSEClient(cache_dir=out_dir / "raw")
    passages: list[Passage] = []
    for symbol in (s.upper() for s in symbols):
        for fetch, limit in ((annual_report_passages, max_reports), (financial_results_passages, max_filings)):
            try:
                passages += fetch(client, symbol, limit)
            except (requests.RequestException, ValueError) as exc:
                print(f"[{symbol}] {fetch.__name__} failed: {exc}")

    chunks = chunk_passages(passages)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "chunks.jsonl"
    with out_file.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks to {out_file}")
    _write_facts(out_dir)  # derive the structured numeric facts alongside the chunks
    return chunks


def load_chunks(out_dir: Path) -> list[Chunk]:
    """Read a previously saved chunks.jsonl file back into a list of Chunk objects,
    one per non-blank line."""
    with (out_dir / "chunks.jsonl").open(encoding="utf-8") as fh:
        return [Chunk(**json.loads(line)) for line in fh if line.strip()]



# This incremental ingestion function allows a single symbol to be fetched and
# appended without rewriting the entire dataset.
def ingest_company_symbol(
    symbol: str,
    out_dir: Path,
    max_reports: int = 1,
    max_filings: int = 4,
) -> list[Chunk]:
    """Add one company to the corpus without rebuilding everything: fetch and chunk
    its filings, then append only the chunks not already in chunks.jsonl (matched by
    chunk id) so the file grows instead of being rewritten. Returns the new chunks."""
    client = NSEClient(cache_dir=out_dir / "raw")
    passages: list[Passage] = []
    sym = symbol.strip().upper()

    # 1. Fetch from NSE
    for fetcher, limit in ((annual_report_passages, max_reports), (financial_results_passages, max_filings)):
        try:
            passages.extend(fetcher(client, sym, limit))
        except (requests.RequestException, ValueError) as exc:
            print(f"[{sym}] {fetcher.__name__} warning: {exc}")

    if not passages:
        return []

    new_chunks = chunk_passages(passages)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "chunks.jsonl"

    existing_ids = set()
    if out_file.exists():
        with out_file.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    existing_ids.add(json.loads(line).get("chunk_id"))

    chunks_to_write = [c for c in new_chunks if c.chunk_id not in existing_ids]

    if chunks_to_write:
        with out_file.open("a", encoding="utf-8") as fh:
            for c in chunks_to_write:
                fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        _write_facts(out_dir)  # refresh the fact table to include the new company

    return chunks_to_write
