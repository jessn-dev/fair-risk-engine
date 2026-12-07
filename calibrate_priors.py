#!/usr/bin/env python3
"""Automated Empirical Data Calibration Pipeline for the FAIR Risk Quantification Engine.

Ingests real historical cyber incident datasets (VCDB JSONs, HHS OCR Wall of Shame CSV,
bundled empirical incidents, Cyentia IRIS benchmarks) and live public APIs (FIRST.org EPSS,
FRED CPI inflation series, SEC EDGAR Form 8-K Item 1.05 filings) to dynamically fit
Beta-PERT (P10/P50/P90) and Lognormal(mu, sigma) FAIR priors.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data_feeds import (
    fetch_epss,
    fetch_fred_cpi_multiplier,
    fetch_sec_8k_cyber_filings,
    fetch_vcdb_github_sample,
    load_empirical_incidents_csv,
    load_vcdb_directory,
)
from src.distributions import fit_lognormal, fit_pert_from_percentiles
from src.fair_engine import load_scenarios
from src.models import EmpiricalPrior

LOGGER = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INCIDENTS_CSV = BASE_DIR / "data" / "empirical_incidents.csv"
DEFAULT_IRIS_PATH = BASE_DIR / "data" / "cyentia_iris_benchmarks.json"
DEFAULT_SCENARIOS_PATH = BASE_DIR / "data" / "scenarios.json"
DEFAULT_OUTPUT_PATH = BASE_DIR / "data" / "calibrated_priors.json"


def estimate_event_loss_from_records(records: float, cost_per_record_usd: float) -> float:
    """Sub-linear empirical cost model reflecting economies of scale in mega-breaches.

    Empirical studies (Cyentia IRIS / Ponemon) show breach cost scales roughly as
    records^0.72 rather than linearly, avoiding unrealistic multi-billion dollar
    estimates on large record counts while remaining accurate for mid-size events.
    """
    if records <= 0:
        return 0.0
    # Calibrated around 10,000 records anchored at cost_per_record_usd
    effective_cpr = cost_per_record_usd * ((10_000.0 / max(records, 100.0)) ** 0.28)
    return round(max(25_000.0, records * effective_cpr), 2)


def calibrate_industry_priors(
    incidents: list[dict[str, Any]],
    iris_benchmarks: dict[str, Any],
    *,
    inflation_factor: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Group historical incidents by industry and fit PERT (P10/P50/P90) and Lognormal priors."""
    cpr_map: dict[str, float] = iris_benchmarks.get("cost_per_record_usd_by_industry", {})
    by_industry: dict[str, list[dict[str, Any]]] = {"All Industries": []}
    for rec in incidents:
        ind = str(rec.get("industry", "General"))
        by_industry.setdefault(ind, []).append(rec)
        by_industry["All Industries"].append(rec)

    calibrated: dict[str, dict[str, Any]] = {}
    for industry, rows in by_industry.items():
        record_counts = [float(r["records_compromised"]) for r in rows if float(r["records_compromised"]) > 0]
        if len(record_counts) < 2:
            continue

        cpr = float(cpr_map.get(industry, cpr_map.get("General", 115.0))) * inflation_factor
        loss_estimates = [estimate_event_loss_from_records(cnt, cpr) for cnt in record_counts]

        _, p10_rec, p50_rec, p90_rec = fit_pert_from_percentiles(record_counts)
        rec_lognorm = fit_lognormal(record_counts)
        loss_pert, _, _, _ = fit_pert_from_percentiles(loss_estimates)
        loss_lognorm = fit_lognormal(loss_estimates)
        sources = sorted({str(r.get("source", "Empirical")) for r in rows})

        prior = EmpiricalPrior(
            group_key=industry,
            sample_size=len(record_counts),
            p10_records=p10_rec,
            p50_records=p50_rec,
            p90_records=p90_rec,
            lognormal_mu=rec_lognorm.mu,
            lognormal_sigma=rec_lognorm.sigma,
            estimated_cost_per_record_usd=round(cpr, 2),
            pert_loss_usd=loss_pert,
            lognormal_loss_usd=loss_lognorm,
            source=", ".join(sources),
        )
        calibrated[industry] = asdict(prior)
    return calibrated


def run_calibration(
    *,
    incidents_csv: str | Path = DEFAULT_INCIDENTS_CSV,
    hhs_csv: str | Path | None = None,
    vcdb_dir: str | Path | None = None,
    fetch_vcdb_live: bool = False,
    base_year: int = 2024,
    offline: bool = False,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Execute the full empirical & live-API calibration pipeline and persist JSON output."""
    iris_benchmarks = json.loads(DEFAULT_IRIS_PATH.read_text(encoding="utf-8"))
    incidents = load_empirical_incidents_csv(incidents_csv)

    if hhs_csv:
        incidents.extend(load_empirical_incidents_csv(hhs_csv))
    if vcdb_dir:
        incidents.extend(load_vcdb_directory(vcdb_dir))
    if fetch_vcdb_live and not offline:
        try:
            incidents.extend(fetch_vcdb_github_sample(limit=15))
        except Exception as exc:
            LOGGER.warning("VCDB GitHub live fetch failed: %s", exc)

    errors: list[str] = []
    fred_meta: dict[str, Any] = {
        "series": "CPIAUCSL",
        "base_year": base_year,
        "inflation_factor": 1.0,
        "mode": "offline_default",
    }
    epss_map: dict[str, dict[str, Any]] = {}
    sec_filings: list[dict[str, Any]] = []

    scenarios = load_scenarios(DEFAULT_SCENARIOS_PATH)
    all_cves = sorted({cve for s in scenarios for cve in s.default_cves})

    if not offline:
        # 1. Live FRED CPI inflation multiplier
        try:
            _, fred_meta = fetch_fred_cpi_multiplier(base_year=base_year)
            fred_meta["mode"] = "live"
        except Exception as exc:
            errors.append(f"FRED CPI error: {exc}")

        # 2. Live FIRST.org EPSS probabilities
        try:
            for rec in fetch_epss(all_cves):
                epss_map[rec.cve_id] = asdict(rec)
        except Exception as exc:
            errors.append(f"FIRST.org EPSS error: {exc}")

        # 3. Live SEC EDGAR 8-K Item 1.05 filings
        try:
            sec_filings = [asdict(f) for f in fetch_sec_8k_cyber_filings(limit=8)]
        except Exception as exc:
            errors.append(f"SEC EDGAR error: {exc}")

    inflation_factor = float(fred_meta.get("inflation_factor", 1.0))
    industry_priors = calibrate_industry_priors(
        incidents, iris_benchmarks, inflation_factor=inflation_factor
    )

    payload = {
        "calibrated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "offline" if offline else "live",
        "total_incidents_analyzed": len(incidents),
        "fred_cpi": fred_meta,
        "epss_scores": epss_map,
        "sec_8k_cyber_filings": sec_filings,
        "industry_priors": industry_priors,
        "cyentia_iris_benchmarks": iris_benchmarks,
        "feed_errors": errors,
    }

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate FAIR Monte Carlo priors from VCDB/HHS datasets and live EPSS/FRED/SEC APIs."
    )
    parser.add_argument("--incidents-csv", default=str(DEFAULT_INCIDENTS_CSV))
    parser.add_argument("--hhs-csv", default=None, help="Optional downloaded HHS OCR Breach Portal CSV.")
    parser.add_argument("--vcdb-dir", default=None, help="Optional local folder of vz-risk/VCDB JSONs.")
    parser.add_argument(
        "--fetch-vcdb-github",
        action="store_true",
        help="Also fetch a live sample of validated VERIS JSONs from github.com/vz-risk/VCDB.",
    )
    parser.add_argument("--base-year", type=int, default=2024, help="Base year for FRED CPI inflation adjustment.")
    parser.add_argument("--offline", action="store_true", help="Skip live API calls (FRED/EPSS/SEC).")
    parser.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT_PATH))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    result = run_calibration(
        incidents_csv=args.incidents_csv,
        hhs_csv=args.hhs_csv,
        vcdb_dir=args.vcdb_dir,
        fetch_vcdb_live=args.fetch_vcdb_github,
        base_year=args.base_year,
        offline=args.offline,
        output_path=args.output,
    )

    print(f"\nCalibrated FAIR priors ({result['mode']}) -> {args.output}")
    print(f"  Empirical incidents analyzed : {result['total_incidents_analyzed']}")
    print(f"  FRED CPI inflation factor    : {result['fred_cpi'].get('inflation_factor')}x")
    print(f"  FIRST.org EPSS CVEs loaded   : {len(result['epss_scores'])}")
    print(f"  SEC EDGAR 8-K 1.05 filings   : {len(result['sec_8k_cyber_filings'])}")
    print("\nIndustry Empirical Record Percentiles (P10 / P50 / P90) & Fitted Lognormal Loss:")
    for ind, p in result["industry_priors"].items():
        lp = p["lognormal_loss_usd"]
        print(
            f"  - {ind:<20} (n={p['sample_size']:>2}): "
            f"P10={p['p10_records']:>8,.0f}  P50={p['p50_records']:>8,.0f}  P90={p['p90_records']:>9,.0f} recs "
            f"| Loss Lognorm(mu={lp['mu']:.2f}, sigma={lp['sigma']:.2f})"
        )
    if result["feed_errors"]:
        print("\nWarnings:", "; ".join(result["feed_errors"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
