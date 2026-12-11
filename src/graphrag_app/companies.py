"""Company registry built from the two CSV files.

The registry is the single source of truth for company names. It is used to:
  * tell the LLM which company filed each PDF and which names it may use,
  * load the structured CSV data into Neo4j with canonical names,
  * merge LLM-created Company nodes that spell a name differently
    ("PayPal Holdings, Inc.") into the canonical node ("PAYPAL").

Joining structured and unstructured data on exact strings breaks silently
(e.g. Company_Filings.csv says "PAYPAL" while Asset_Manager_Holdings.csv says
"PAYPAL HLDGS INC"), so every comparison goes through normalize_company_name().
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Legal-form words that don't identify a company.
_SUFFIXES = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "HLDGS",
    "HOLDINGS", "LTD", "LIMITED", "LLC", "LP", "PLC", "SA", "AG", "NV",
}
_ABBREVIATIONS = {"INTERNATIONAL": "INTL", "MANAGEMENT": "MGMT"}


def normalize_company_name(name: str) -> str:
    """'PayPal Holdings, Inc.' -> 'PAYPAL'; 'Amazon.com, Inc.' -> 'AMAZON'."""
    text = name.upper().replace(".COM", " ")
    text = re.sub(r"[^A-Z0-9& ]+", " ", text)
    words = [_ABBREVIATIONS.get(w, w) for w in text.split()]
    if words and words[0] == "THE":
        words = words[1:]
    while len(words) > 1 and words[-1] in _SUFFIXES:
        words.pop()
    return " ".join(words)


@dataclass
class CompanyRecord:
    name: str  # canonical name, as written in Company_Filings.csv when present
    ticker: str | None = None
    cik: int | None = None
    cusip6: str | None = None
    cusip: str | None = None
    documents: list[str] = field(default_factory=list)  # PDF file names it filed
    aliases: set[str] = field(default_factory=set)  # other spellings seen

    @property
    def key(self) -> str:
        return normalize_company_name(self.name)


@dataclass
class Holding:
    manager_name: str
    manager_cik: int | None
    company: str  # canonical company name
    cusip: str
    shares: int | None
    value: float | None
    share_value: float | None
    position_status: str | None
    report_date: str | None  # ISO date
    source: str | None


@dataclass
class CompanyRegistry:
    companies: dict[str, CompanyRecord] = field(default_factory=dict)  # by normalized key
    holdings: list[Holding] = field(default_factory=list)

    def get(self, name: str) -> CompanyRecord | None:
        return self.companies.get(normalize_company_name(name))

    def filer_of(self, file_name: str) -> CompanyRecord | None:
        for record in self.companies.values():
            if file_name in record.documents:
                return record
        return None

    def find_in_text(self, text: str) -> list[str]:
        """Canonical names of the companies a question mentions.

        Matches whole words against each company's normalized name, its
        aliases and its ticker: "How does Nvidia's ..." -> NVIDIA CORPORATION,
        "PayPal Holdings" -> PAYPAL, "AAPL" -> APPLE INC.
        """
        def words_of(s: str) -> str:
            words = re.sub(r"[^A-Z0-9& ]+", " ", s).split()
            return " " + " ".join(_ABBREVIATIONS.get(w, w) for w in words) + " "

        upper = text.upper()
        # Two readings: possessive dropped ("NVIDIA'S" -> "NVIDIA") and
        # apostrophe dropped ("MCDONALD'S" -> "MCDONALDS").
        readings = (
            words_of(re.sub(r"['’]", "", re.sub(r"['’]S\b", "", upper))),
            words_of(re.sub(r"['’]", "", upper)),
        )
        found = []
        for record in self.companies.values():
            terms = {record.key} | {normalize_company_name(a) for a in record.aliases}
            if record.ticker:
                terms.add(record.ticker.upper())
            if any(term and f" {term} " in reading for term in terms for reading in readings):
                found.append(record.name)
        return sorted(found)

    @property
    def names(self) -> list[str]:
        return sorted(r.name for r in self.companies.values())

    def _record(self, name: str) -> CompanyRecord:
        key = normalize_company_name(name)
        record = self.companies.get(key)
        if record is None:
            record = self.companies[key] = CompanyRecord(name=name.strip())
        elif name.strip() != record.name:
            record.aliases.add(name.strip())
        return record


def _int(value: str | None) -> int | None:
    try:
        return int(float(value)) if value not in (None, "") else None
    except ValueError:
        return None


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _iso_date(value: str | None) -> str | None:
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value or "", fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _file_name(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1].strip()


def load_registry(filings_csv: Path, holdings_csv: Path) -> CompanyRegistry:
    """Read both CSVs. Missing files are allowed (the registry is then partial)."""
    registry = CompanyRegistry()

    if filings_csv.exists():
        with filings_csv.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if not (row.get("name") or "").strip():
                    continue
                record = registry._record(row["name"])
                record.ticker = record.ticker or (row.get("ticker") or None)
                record.cik = record.cik or _int(row.get("cik"))
                record.cusip6 = record.cusip6 or (row.get("cusip6") or None)
                record.cusip = record.cusip or (row.get("cusip") or None)
                path = row.get("path_Mac_ix") or row.get("path_Windows") or row.get("path") or ""
                if path and _file_name(path) not in record.documents:
                    record.documents.append(_file_name(path))

    if holdings_csv.exists():
        with holdings_csv.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if not (row.get("companyName") or "").strip():
                    continue
                record = registry._record(row["companyName"])
                # 13F holdings data carries the trading ticker; prefer it.
                record.ticker = row.get("ticker") or record.ticker
                record.cusip6 = record.cusip6 or (row.get("cusip6") or None)
                registry.holdings.append(
                    Holding(
                        manager_name=row["managerName"].strip(),
                        manager_cik=_int(row.get("managerCik")),
                        company=record.name,
                        cusip=(row.get("cusip") or "").strip(),
                        shares=_int(row.get("shares")),
                        value=_float(row.get("Value")),
                        share_value=_float(row.get("share_value")),
                        position_status=row.get("position_status") or None,
                        report_date=_iso_date(row.get("reportCalendarOrQuarter")),
                        source=row.get("source") or None,
                    )
                )
    return registry
