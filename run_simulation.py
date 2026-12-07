#!/usr/bin/env python3
"""Zero-dependency CLI runner for FAIR Monte Carlo Risk Quantification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.fair_engine import (
    calibrate_vulnerability_from_epss,
    evaluate_control_rosi,
    load_scenarios,
    run_fair_simulation,
)
from src.models import EpssRecord
from src.reporting import fmt_usd, write_executive_reports

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SCENARIOS = BASE_DIR / "data" / "scenarios.json"
DEFAULT_PRIORS = BASE_DIR / "data" / "calibrated_priors.json"
DEFAULT_OUTPUT = BASE_DIR / "output"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run FAIR Monte Carlo cyber risk simulations and generate executive probability reports."
    )
    parser.add_argument("-s", "--scenarios", default=str(DEFAULT_SCENARIOS))
    parser.add_argument("-p", "--priors", default=str(DEFAULT_PRIORS))
    parser.add_argument("-o", "--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("-n", "--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--apply-epss",
        action="store_true",
        help="Dynamically override each scenario's Vulnerability using FIRST.org EPSS records from calibrated_priors.json.",
    )
    parser.add_argument(
        "--apply-cpi",
        action="store_true",
        default=True,
        help="Scale historical loss magnitudes using live FRED CPI inflation factor (enabled by default).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scenarios = load_scenarios(args.scenarios)

    priors: dict[str, Any] = {}
    priors_path = Path(args.priors)
    if priors_path.exists():
        priors = json.loads(priors_path.read_text(encoding="utf-8"))

    inflation_factor = (
        float(priors.get("fred_cpi", {}).get("inflation_factor", 1.0))
        if args.apply_cpi
        else 1.0
    )
    epss_cache = priors.get("epss_scores", {})

    summaries = []
    rosi_results = []

    for sc in scenarios:
        if args.apply_epss and sc.default_cves:
            matched_epss = [
                EpssRecord(**epss_cache[cve])
                for cve in sc.default_cves
                if cve in epss_cache
            ]
            if matched_epss:
                sc.vulnerability_pert = calibrate_vulnerability_from_epss(matched_epss)

        summary = run_fair_simulation(
            sc,
            iterations=args.iterations,
            seed=args.seed,
            inflation_factor=inflation_factor,
        )
        summaries.append(summary)

        # Evaluate a representative control investment for the first two flagship scenarios
        if sc.scenario_id == "SCN-001":
            _, _, rosi = evaluate_control_rosi(
                sc,
                control_name="Automated DB Activity Monitoring + Tokenization (SCN-001)",
                annual_control_cost_usd=220_000.0,
                vulnerability_reduction_pct=45.0,
                loss_magnitude_reduction_pct=30.0,
                iterations=args.iterations,
                seed=args.seed,
                inflation_factor=inflation_factor,
            )
            rosi_results.append(rosi)
        elif sc.scenario_id == "SCN-002":
            _, _, rosi = evaluate_control_rosi(
                sc,
                control_name="Immutable Backups + Zero-Trust Micro-Segmentation (SCN-002)",
                annual_control_cost_usd=350_000.0,
                vulnerability_reduction_pct=35.0,
                loss_magnitude_reduction_pct=45.0,
                iterations=args.iterations,
                seed=args.seed,
                inflation_factor=inflation_factor,
            )
            rosi_results.append(rosi)

    paths = write_executive_reports(
        summaries,
        args.output_dir,
        rosi_results=rosi_results,
        calibration_meta=priors,
    )

    header = (
        f"{'ID':<8} {'SCENARIO':<42} {'LEF':>6} {'EAL':>10} "
        f"{'P50':>10} {'90% VaR':>10} {'95% VaR':>10} {'P(>Tol)':>8}"
    )
    print("\n" + header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.scenario_id:<8} {s.scenario_name[:42]:<42} {s.mean_lef:>5.2f}x "
            f"{fmt_usd(s.expected_annual_loss):>10} {fmt_usd(s.median_annual_loss):>10} "
            f"{fmt_usd(s.var_90):>10} {fmt_usd(s.var_95):>10} {s.prob_exceed_tolerance * 100:>7.1f}%"
        )

    print(
        f"\nExecutive reports written (CPI factor {inflation_factor:.4f}x, N={args.iterations:,}):\n"
        f"  - HTML Report (SVG Charts): {paths['html']}\n"
        f"  - Markdown Brief          : {paths['markdown']}\n"
        f"  - JSON Export             : {paths['json']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
