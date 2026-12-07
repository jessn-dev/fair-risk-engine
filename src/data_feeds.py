"""Live public API clients and open-source incident dataset parsers for FAIR calibration.

Supported live public APIs (zero paid API keys required):
  1. FIRST.org EPSS API          - https://api.first.org/data/v1/epss
  2. FRED CPI Inflation Series   - https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL
  3. SEC EDGAR EFTS (8-K 1.05)   - https://efts.sec.gov/LATEST/search-index
  4. VERIS Community DB (VCDB)   - https://github.com/vz-risk/VCDB (JSON files)
  5. HHS OCR Breach Portal CSV   - https://ocrportal.hhs.gov/ocr/breach/breach_report.jsf
"""

from __future__ import annotations

import csv
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .models import EpssRecord, SecIncidentFiling

LOGGER = logging.getLogger(__name__)

EPSS_API_URL = "https://api.first.org/data/v1/epss"
FRED_CPI_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
SEC_EDGAR_EFTS_URL = "https://efts.sec.gov/LATEST/search-index"
VCDB_GITHUB_CONTENTS_URL = "https://api.github.com/repos/vz-risk/VCDB/contents/data/json/validated"

# SEC EDGAR requires a descriptive User-Agent identifying the application & contact email
DEFAULT_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT", "FAIRRiskQuantEngine/1.0 (grc-research@example.com)"
)


def _http_get_text(url: str, *, timeout: int = 12, headers: dict[str, str] | None = None) -> str:
    req_headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": "*/*"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


# ----------------------------------------------------------------------
# 1. FIRST.org EPSS API (Vulnerability / Susceptibility calibration)
# ----------------------------------------------------------------------
def fetch_epss(cve_ids: list[str], *, timeout: int = 10) -> list[EpssRecord]:
    """Query FIRST.org EPSS API for 30-day exploitation probabilities of one or more CVEs."""
    cleaned = [c.strip().upper() for c in cve_ids if c.strip()]
    if not cleaned:
        return []
    query = urllib.parse.urlencode({"cve": ",".join(cleaned)})
    raw = _http_get_text(f"{EPSS_API_URL}?{query}", timeout=timeout)
    payload = json.loads(raw)
    records: list[EpssRecord] = []
    for item in payload.get("data", []):
        records.append(
            EpssRecord(
                cve_id=str(item.get("cve", "")).upper(),
                epss_probability=float(item.get("epss", 0.0)),
                percentile=float(item.get("percentile", 0.0)),
                date=str(item.get("date", "")),
            )
        )
    return records


# ----------------------------------------------------------------------
# 2. FRED CPI Inflation Multiplier (Current-year dollar adjustment)
# ----------------------------------------------------------------------
def fetch_fred_cpi_multiplier(
    base_year: int = 2024, *, timeout: int = 10
) -> tuple[float, dict[str, Any]]:
    """Fetch live U.S. CPI (CPIAUCSL) from FRED and compute inflation factor from `base_year` to latest."""
    csv_text = _http_get_text(FRED_CPI_CSV_URL, timeout=timeout)
    rows = list(csv.reader(csv_text.splitlines()))
    if len(rows) < 2:
        raise ValueError("FRED CPI CSV returned insufficient rows.")

    base_values: list[float] = []
    latest_date = ""
    latest_cpi = 0.0

    for row in rows[1:]:
        if len(row) < 2:
            continue
        date_str, val_str = row[0].strip(), row[1].strip()
        if not val_str or val_str == ".":
            continue
        try:
            cpi_val = float(val_str)
        except ValueError:
            continue
        if date_str.startswith(f"{base_year}-"):
            base_values.append(cpi_val)
        latest_date = date_str
        latest_cpi = cpi_val

    if not base_values or latest_cpi <= 0.0:
        raise ValueError(f"Could not compute FRED CPI multiplier for base_year={base_year}.")

    base_avg = sum(base_values) / len(base_values)
    multiplier = round(latest_cpi / base_avg, 4)
    meta = {
        "series": "CPIAUCSL",
        "base_year": base_year,
        "base_year_avg_cpi": round(base_avg, 3),
        "latest_date": latest_date,
        "latest_cpi": round(latest_cpi, 3),
        "inflation_factor": multiplier,
    }
    return multiplier, meta


# ----------------------------------------------------------------------
# 3. SEC EDGAR Full-Text Search (Form 8-K Item 1.05 Material Cyber Events)
# ----------------------------------------------------------------------
def fetch_sec_8k_cyber_filings(
    query: str = '"Item 1.05" cybersecurity',
    *,
    limit: int = 8,
    timeout: int = 12,
) -> list[SecIncidentFiling]:
    """Search SEC EDGAR EFTS for real Form 8-K Item 1.05 material cybersecurity disclosures."""
    params = urllib.parse.urlencode({"q": query, "forms": "8-K"})
    raw = _http_get_text(
        f"{SEC_EDGAR_EFTS_URL}?{params}",
        timeout=timeout,
        headers={"Accept": "application/json"},
    )
    payload = json.loads(raw)
    hits = payload.get("hits", {}).get("hits", [])
    filings: list[SecIncidentFiling] = []

    for hit in hits[:limit]:
        src = hit.get("_source", {})
        display_names = src.get("display_names") or []
        entity = str(display_names[0]) if display_names else "Unknown Registrant"
        ciks = src.get("ciks") or [""]
        cik_raw = str(ciks[0]).lstrip("0") or "0"
        adsh = str(src.get("adsh", ""))
        adsh_nodash = adsh.replace("-", "")
        url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_raw}/{adsh_nodash}/{adsh}-index.htm"
            if adsh
            else "https://www.sec.gov/edgar/search/"
        )
        filings.append(
            SecIncidentFiling(
                entity_name=entity,
                cik=cik_raw,
                form=str(src.get("form", "8-K")),
                filed_date=str(src.get("file_date", "")),
                adsh=adsh,
                url=url,
            )
        )
    return filings


# ----------------------------------------------------------------------
# 4. Empirical Incident Loaders: HHS OCR Breach CSV & VCDB JSONs
# ----------------------------------------------------------------------
NAICS_PREFIX_TO_INDUSTRY = {
    "62": "Healthcare",
    "52": "Financial Services",
    "51": "Technology",
    "54": "Technology",
    "44": "Retail",
    "45": "Retail",
    "31": "Manufacturing",
    "32": "Manufacturing",
    "33": "Manufacturing",
    "92": "Public Sector",
}


def load_empirical_incidents_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Load either the bundled empirical CSV OR an official HHS OCR Breach Portal CSV export."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Empirical incidents CSV not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        is_hhs_raw = "Individuals Affected" in headers or "Type of Breach" in headers

        for row in reader:
            if is_hhs_raw:
                raw_count = str(row.get("Individuals Affected", "")).replace(",", "").strip()
                if not raw_count.isdigit():
                    continue
                records.append(
                    {
                        "source": "HHS OCR Wall of Shame",
                        "industry": "Healthcare",
                        "vector": str(row.get("Type of Breach", "Hacking/IT Incident")).strip()
                        or "Hacking/IT Incident",
                        "records_compromised": int(raw_count),
                        "year": str(row.get("Breach Submission Date", ""))[-4:] or "2024",
                    }
                )
            else:
                raw_count = str(row.get("records_compromised", "")).replace(",", "").strip()
                if not raw_count:
                    continue
                try:
                    rec_count = int(float(raw_count))
                except ValueError:
                    continue
                records.append(
                    {
                        "source": str(row.get("source", "VCDB/HHS Empirical")).strip(),
                        "industry": str(row.get("industry", "General")).strip(),
                        "vector": str(row.get("vector", "Hacking")).strip(),
                        "records_compromised": rec_count,
                        "year": str(row.get("year", "2024")).strip(),
                    }
                )
    return records


def parse_vcdb_json(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Extract normalized industry, vector, and record count from a VERIS (VCDB) incident JSON."""
    data_total = (
        payload.get("attribute", {})
        .get("confidentiality", {})
        .get("data_total")
    )
    if not isinstance(data_total, (int, float)) or data_total <= 0:
        return None

    naics = str(payload.get("victim", {}).get("industry", ""))
    industry = NAICS_PREFIX_TO_INDUSTRY.get(naics[:2], "General")

    action = payload.get("action", {})
    if "malware" in action:
        vector = "Ransomware/Malware"
    elif "hacking" in action:
        vector = "Hacking/IT Incident"
    elif "misuse" in action:
        vector = "Insider Misuse"
    elif "social" in action:
        vector = "Social Engineering"
    else:
        vector = "Other"

    year = str(payload.get("timeline", {}).get("incident", {}).get("year", "2024"))
    return {
        "source": "VERIS Community Database (VCDB)",
        "industry": industry,
        "vector": vector,
        "records_compromised": int(data_total),
        "year": year,
    }


def load_vcdb_directory(vcdb_dir: str | Path, *, max_files: int = 500) -> list[dict[str, Any]]:
    """Parse local VCDB validated JSON files (e.g., from a clone of github.com/vz-risk/VCDB)."""
    root = Path(vcdb_dir)
    if not root.exists():
        raise FileNotFoundError(f"VCDB directory not found: {root}")
    records: list[dict[str, Any]] = []
    for idx, json_file in enumerate(sorted(root.glob("*.json"))):
        if idx >= max_files:
            break
        try:
            payload = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        parsed = parse_vcdb_json(payload)
        if parsed:
            records.append(parsed)
    return records


def fetch_vcdb_github_sample(*, limit: int = 15, timeout: int = 12) -> list[dict[str, Any]]:
    """Fetch a small live sample of validated VERIS JSON incidents directly from vz-risk/VCDB on GitHub."""
    raw = _http_get_text(
        VCDB_GITHUB_CONTENTS_URL,
        timeout=timeout,
        headers={"Accept": "application/vnd.github+json"},
    )
    entries = json.loads(raw)
    if not isinstance(entries, list):
        return []

    records: list[dict[str, Any]] = []
    for entry in entries[: limit * 3]:
        if len(records) >= limit:
            break
        download_url = entry.get("download_url")
        if not download_url or not str(entry.get("name", "")).endswith(".json"):
            continue
        try:
            incident_raw = _http_get_text(download_url, timeout=timeout)
            parsed = parse_vcdb_json(json.loads(incident_raw))
            if parsed:
                records.append(parsed)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            continue
    return records
