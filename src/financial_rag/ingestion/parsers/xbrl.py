"""Read a quarterly results filing in XBRL (an XML format for financial data) and
pull out the headline numbers (revenue, profit, EPS, and so on). It groups the
facts by reporting period and formats values into readable rupee amounts."""

import re
from datetime import date
from collections import defaultdict
from defusedxml import ElementTree as SafeET


# --- Quarterly results (XBRL) ---------------------------------------------
RELEVANT_FACT = re.compile(
    r"Revenue|Income|Expense|Profit|Loss|Tax|EarningsPerShare|Depreciation|Amortisation|"
    r"FinanceCost|EmployeeBenefit|CostOfMaterials|Dividend|PaidUp|Exceptional",
)
SKIP_FACT = re.compile(r"Description|Details|Text|Remarks|Date|Whether|Name|Code|Type")

# NSE XBRL context ids: "One*" = current period, "Four*" = year-to-date. Both often carry
# the *same* dates, so facts must be grouped by context id rather than by period.
NSE_CONTEXT_GROUPS = {"One": "current", "Four": "ytd"}



def _local(tag: str) -> str:
    """Strip the XML namespace prefix from a tag, leaving just the plain name
    (e.g. "{...}Revenue" becomes "Revenue")."""
    return tag.rsplit("}", 1)[-1]


def _humanize(name: str) -> str:
    """Turn a squashed XBRL field name into readable words by inserting spaces at
    the capital letters (e.g. "ProfitBeforeTax" becomes "Profit Before Tax")."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)


def _fmt_value(value: float, unit: str) -> str:
    """Format a raw number into a human-readable string based on its unit: rupee
    amounts become crores (1 crore = 10 million), per-share values keep their rupee
    sign, and anything else is shown as a plain number."""
    unit = unit.lower()
    if unit == "inr":
        return f"₹{value / 1e7:,.2f} crore"
    if "pershare" in unit:
        return f"₹{value:,.2f} per share"
    return f"{value:,.2f}"


def parse_xbrl_facts(xml_bytes: bytes) -> dict[str, dict]:
    """Read an XBRL filing and extract the headline financial facts, split into the
    current period and the year-to-date period. It ignores segment/breakdown numbers
    and non-financial fields (names, dates, descriptions), keeping only the main
    figures and the dates they cover.

    Returns {"current"|"ytd": {"start", "end", "values": {label: (value, unit)}}}."""
    root = SafeET.fromstring(xml_bytes)
    contexts: dict[str, tuple | None] = {}
    for ctx in root.iter():
        if _local(ctx.tag) != "context":
            continue
        # Contexts with segment/scenario dimensions are breakdowns, not headline numbers.
        if any(_local(e.tag) in ("segment", "scenario") for e in ctx.iter()):
            contexts[ctx.get("id", "")] = None
            continue
        d = {_local(e.tag): (e.text or "").strip() for e in ctx.iter()
            if _local(e.tag) in ("startDate", "endDate", "instant")}
        contexts[ctx.get("id", "")] = (d.get("startDate") or d.get("instant"), d.get("endDate") or d.get("instant"))

    facts: dict = defaultdict(lambda: {"start": None, "end": None, "values": {}})
    for el in root:
        ref = el.get("contextRef", "")
        period = contexts.get(ref)
        group = next((g for prefix, g in NSE_CONTEXT_GROUPS.items() if ref.startswith(prefix)), None)
        name = _local(el.tag)
        if period is None or group is None or not RELEVANT_FACT.search(name) or SKIP_FACT.search(name):
            continue
        try:
            value = float((el.text or "").strip())
        except ValueError:
            continue
        entry = facts[group]
        if period[0] != period[1]:  # duration context defines the reporting period
            entry["start"], entry["end"] = period
        entry["end"] = entry["end"] or period[1]
        entry["values"][_humanize(name)] = (value, el.get("unitRef", ""))
    return dict(facts)


def _period_label(start: str | None, end: str | None) -> str:
    """Name a reporting period from its start/end dates: "Quarter" for a short span,
    "Year" for a long one, "Year-to-date" in between, and "As at" for a single
    point-in-time date (used for balance-sheet snapshots)."""
    if not start or not end or start == end:
        return "As at"
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days
    return "Quarter" if days < 100 else "Year" if days > 300 else "Year-to-date"
