import re
import unicodedata
import zipfile
from collections import Counter
import io
from pypdf import PdfReader



# --------------------------------------------------------------------------- #
# 2. EXTRACT + CLEAN
# --------------------------------------------------------------------------- #



FIN_TERMS = re.compile(
    r"\b(revenue|turnover|income|profit|loss|ebitda|ebit|margin|earnings per share|eps|"
    r"dividend|cash flows?|balance sheet|assets|liabilities|equity|borrowings|debt|"
    r"net worth|capex|capital expenditure|depreciation|finance costs?|tax|segment|"
    r"crore|lakh|rs\.?|inr|fy\s?\d{2,4}|year[- ]on[- ]year|y-o-y|growth|order book|"
    r"deal wins|attrition|operating cash)\b",
    re.I,
)

# (section name, heading regex) - matched against the top of each raw page.
_SECTION_HEADINGS = [
    ("Financial Highlights", r"financial highlights|key (financial )?(highlights|metrics|performance indicators)"),
    ("Management Discussion and Analysis", r"management'?s? discussion (and|&) analysis"),
    ("Board's Report", r"(board'?s|directors'?) report"),
    ("Independent Auditor's Report", r"independent auditor'?s? report"),
    ("Consolidated Financial Statements", r"consolidated (financial statements|balance sheet|statement of profit)"),
    ("Standalone Financial Statements", r"standalone (financial statements|balance sheet|statement of profit)"),
    ("Notes to Financial Statements", r"notes (to|forming part of) the (standalone |consolidated )?financial statements"),
    ("Notice of AGM", r"notice is hereby given|notice of (the )?\w+ annual general meeting"),
    ("Corporate Governance", r"report on corporate governance|corporate governance report"),
    ("BRSR", r"business responsibility (and|&) sustainability report"),
    ("CSR", r"annual report on (csr|corporate social responsibility)"),
    ("Secretarial Audit", r"secretarial audit report"),
]
SECTION_PATTERNS = [(name, re.compile(pat, re.I)) for name, pat in _SECTION_HEADINGS]
CORE_SECTIONS = {
    "Financial Highlights",
    "Management Discussion and Analysis",
    "Consolidated Financial Statements",
    "Standalone Financial Statements",
    "Notes to Financial Statements",
}
EXCLUDED_SECTIONS = {"Notice of AGM", "Corporate Governance", "BRSR", "CSR", "Secretarial Audit"}

PAGE_NUM_LINE = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.I)
NOISE_LINE = re.compile(r"^(www\. |https?://)\S+$|^[\W_]+$", re.I)
NUMERIC_ROW = re.compile(r"\d[\d,.]*\s+\(?-?\d[\d,.]*\)?")
MIN_PAGE_WORDS = 40
MIN_FIN_DENSITY = 0.025


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join hyphenated line breaks
    # Some report fonts map the ₹ glyph to "H"/"J"/"" (e.g. "H 95,754 crore", "(J Crore)").
    text = re.sub(r"(?<![A-Za-z])[HJ`](?=(\d[\d,.]*\s*)?(?:crore|lakh)\b)", "₹", text)
    return re.sub(r"[ \t]+", " ", text)


def _pdf_bytes(blob: bytes) -> bytes:
    # Some NSE annual reports are published as .zip archives.
    if blob[:2] != b"PK":
        return blob
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        pdfs = [i for i in zf.infolist() if i.filename.lower().endswith(".pdf")]
        if not pdfs:
            raise ValueError("Archive contains no PDF")
        return zf.read(max(pdfs, key=lambda i: i.file_size))


def extract_pdf_pages(pdf_bytes: bytes) -> list[str]:
    pages = []
    for page in PdfReader(io.BytesIO(pdf_bytes)).pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # pypdf raises a variety of errors on malformed pages
            pages.append("")
    return pages


def find_repeated_lines(pages: list[str], min_ratio: float = 0.2) -> set[str]:
    """Lines appearing on many pages are running headers/footers."""
    counts = Counter()
    for page in pages:
        counts.update({ln.strip().lower() for ln in page.splitlines() if len(ln.strip()) >= 8})
    threshold = max(3, int(len(pages) * min_ratio))
    return {ln for ln, c in counts.items() if c >= threshold}


def detect_section(page: str) -> str | None:
    head = page[:400]
    best = None
    for name, pattern in SECTION_PATTERNS:
        m = pattern.search(head)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    return best[1] if best else None


def clean_page(page: str, repeated: set[str]) -> str:
    lines: list[str] = []
    for raw in page.splitlines():
        s = raw.strip()
        if not s or PAGE_NUM_LINE.match(s) or NOISE_LINE.match(s) or s.lower() in repeated:
            continue
        if lines and lines[-1] == s:
            continue
        # Re-flow prose broken across PDF lines; keep table rows on their own line.
        if lines and not re.search(r"[.:;!?]$", lines[-1]) and not NUMERIC_ROW.search(s) \
                and not NUMERIC_ROW.search(lines[-1]):
            lines[-1] += " " + s
        else:
            lines.append(s)
    return "\n".join(lines)


def extract_relevant_pages(raw_pages: list[str]) -> list[tuple[int, str, str]]:
    """Return (page_no, section, cleaned_text) for financially relevant pages only."""
    pages = [_normalise(p) for p in raw_pages]
    repeated = find_repeated_lines(pages)
    kept, section = [], "Front Matter"
    for page_no, page in enumerate(pages, start=1):
        section = detect_section(page) or section
        if section in EXCLUDED_SECTIONS:
            continue
        text = clean_page(page, repeated)
        words = len(text.split())
        if words < MIN_PAGE_WORDS:
            continue
        density = (len(FIN_TERMS.findall(text)) + text.count("₹")) / words
        if section in CORE_SECTIONS or density >= MIN_FIN_DENSITY:
            kept.append((page_no, section, text))
    return kept
