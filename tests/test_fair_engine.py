"""Unit tests for the FAIR Monte Carlo Risk Quantification Engine."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import calibrate_priors
import run_simulation
from src.data_feeds import load_empirical_incidents_csv, parse_vcdb_json
from src.distributions import (
    fit_lognormal,
    fit_pert_from_percentiles,
    percentile,
    sample_lognormal,
    sample_pert,
    sample_poisson,
)
from src.fair_engine import (
    calibrate_vulnerability_from_epss,
    evaluate_control_rosi,
    load_scenarios,
    run_fair_simulation,
)
from src.models import EpssRecord, LognormalParams, PertParams

ROOT_DIR = Path(__file__).resolve().parent.parent
SCENARIOS_PATH = ROOT_DIR / "data" / "scenarios.json"
INCIDENTS_CSV = ROOT_DIR / "data" / "empirical_incidents.csv"


class TestDistributions(unittest.TestCase):
    def test_pert_bounds_and_mean(self) -> None:
        rng = random.Random(123)
        p = PertParams(10.0, 20.0, 50.0)
        draws = [sample_pert(rng, p) for _ in range(5_000)]
        self.assertGreaterEqual(min(draws), 10.0)
        self.assertLessEqual(max(draws), 50.0)
        # Theoretical PERT mean = (min + 4*mode + max) / 6 = 140 / 6 = 23.333
        mean = sum(draws) / len(draws)
        self.assertAlmostEqual(mean, 23.33, delta=0.6)

    def test_lognormal_fit_and_sampling(self) -> None:
        rng = random.Random(7)
        true_params = LognormalParams(mu=12.0, sigma=1.1)
        samples = [sample_lognormal(rng, true_params) for _ in range(4_000)]
        fitted = fit_lognormal(samples)
        self.assertAlmostEqual(fitted.mu, 12.0, delta=0.08)
        self.assertAlmostEqual(fitted.sigma, 1.1, delta=0.08)

    def test_poisson_mean(self) -> None:
        rng = random.Random(99)
        draws = [sample_poisson(rng, 4.5) for _ in range(4_000)]
        self.assertAlmostEqual(sum(draws) / len(draws), 4.5, delta=0.15)
        self.assertEqual(sample_poisson(rng, 0.0), 0)

    def test_pert_fit_from_percentiles(self) -> None:
        values = [100, 200, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]
        pert, p10, p50, p90 = fit_pert_from_percentiles(values)
        self.assertLessEqual(p10, p50)
        self.assertLessEqual(p50, p90)
        self.assertEqual(pert.minimum, p10)
        self.assertEqual(pert.most_likely, p50)
        self.assertEqual(pert.maximum, p90)
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0], 50.0), 2.0)


class TestFairEngineAndCalibration(unittest.TestCase):
    def test_simulation_determinism_and_quantile_monotonicity(self) -> None:
        scenarios = load_scenarios(SCENARIOS_PATH)
        sc = scenarios[0]
        r1 = run_fair_simulation(sc, iterations=3_000, seed=42, inflation_factor=1.0)
        r2 = run_fair_simulation(sc, iterations=3_000, seed=42, inflation_factor=1.0)
        self.assertEqual(r1.expected_annual_loss, r2.expected_annual_loss)
        self.assertEqual(r1.var_95, r2.var_95)

        self.assertLessEqual(r1.p10_annual_loss, r1.median_annual_loss)
        self.assertLessEqual(r1.median_annual_loss, r1.var_90)
        self.assertLessEqual(r1.var_90, r1.var_95)
        self.assertLessEqual(r1.var_95, r1.var_99)
        self.assertGreaterEqual(r1.cvar_95, r1.var_95)
        self.assertGreater(len(r1.exceedance_curve), 5)
        self.assertEqual(len(r1.histogram_bins), 24)

        # Inflation factor scales losses linearly when seed is held fixed
        r_infl = run_fair_simulation(sc, iterations=3_000, seed=42, inflation_factor=1.10)
        self.assertAlmostEqual(
            r_infl.expected_annual_loss / r1.expected_annual_loss, 1.10, delta=0.01
        )

    def test_epss_vulnerability_calibration(self) -> None:
        high_epss = [EpssRecord("CVE-2023-34362", 0.97, 0.999, "2026-12-06")]
        low_epss = [EpssRecord("CVE-2024-99999", 0.01, 0.20, "2026-12-06")]
        v_high = calibrate_vulnerability_from_epss(high_epss, control_resistance=0.35)
        v_low = calibrate_vulnerability_from_epss(low_epss, control_resistance=0.35)
        self.assertGreater(v_high.most_likely, v_low.most_likely)
        self.assertLessEqual(v_high.maximum, 0.98)

    def test_control_rosi_calculation(self) -> None:
        scenarios = load_scenarios(SCENARIOS_PATH)
        _, _, rosi = evaluate_control_rosi(
            scenarios[1],
            control_name="Phishing-Resistant MFA",
            annual_control_cost_usd=150_000.0,
            tef_reduction_pct=40.0,
            vulnerability_reduction_pct=35.0,
            loss_magnitude_reduction_pct=0.0,
            iterations=3_000,
            seed=42,
        )
        self.assertEqual(rosi.tef_reduction_pct, 40.0)
        self.assertLess(rosi.mitigated_eal, rosi.baseline_eal)
        self.assertAlmostEqual(
            rosi.annual_risk_reduction_usd,
            rosi.baseline_eal - rosi.mitigated_eal,
            delta=0.05,
        )
        self.assertAlmostEqual(
            rosi.net_annual_benefit_usd,
            rosi.annual_risk_reduction_usd - 150_000.0,
            delta=0.05,
        )

    def test_hhs_csv_and_vcdb_json_parsers(self) -> None:
        vcdb_sample = {
            "victim": {"industry": "622110"},
            "attribute": {"confidentiality": {"data_total": 45000}},
            "action": {"malware": {"variety": ["Ransomware"]}},
            "timeline": {"incident": {"year": 2024}},
        }
        parsed = parse_vcdb_json(vcdb_sample)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["industry"], "Healthcare")
        self.assertEqual(parsed["vector"], "Ransomware/Malware")
        self.assertEqual(parsed["records_compromised"], 45000)

        with tempfile.TemporaryDirectory() as tmp:
            hhs_file = Path(tmp) / "hhs_breaches.csv"
            hhs_file.write_text(
                "Name of Covered Entity,Individuals Affected,Type of Breach,Breach Submission Date\n"
                'Regional Health,"12,500",Hacking/IT Incident,05/14/2024\n',
                encoding="utf-8",
            )
            hhs_rows = load_empirical_incidents_csv(hhs_file)
            self.assertEqual(len(hhs_rows), 1)
            self.assertEqual(hhs_rows[0]["records_compromised"], 12500)
            self.assertEqual(hhs_rows[0]["industry"], "Healthcare")

    def test_calibration_and_cli_reporting_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            priors_out = Path(tmp) / "calibrated_priors.json"
            exit_cal = calibrate_priors.main(
                ["--incidents-csv", str(INCIDENTS_CSV), "--offline", "-o", str(priors_out)]
            )
            self.assertEqual(exit_cal, 0)
            self.assertTrue(priors_out.exists())
            priors = json.loads(priors_out.read_text(encoding="utf-8"))
            self.assertIn("Healthcare", priors["industry_priors"])

            report_dir = Path(tmp) / "reports"
            exit_sim = run_simulation.main(
                [
                    "--scenarios",
                    str(SCENARIOS_PATH),
                    "--priors",
                    str(priors_out),
                    "--output-dir",
                    str(report_dir),
                    "--iterations",
                    "1000",
                ]
            )
            self.assertEqual(exit_sim, 0)
            html_file = report_dir / "risk_quantification_report.html"
            md_file = report_dir / "risk_quantification_report.md"
            json_file = report_dir / "risk_quantification_report.json"
            self.assertTrue(html_file.exists())
            self.assertTrue(md_file.exists())
            self.assertTrue(json_file.exists())
            self.assertIn("<svg", html_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
