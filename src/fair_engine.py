"""Core FAIR (Factor Analysis of Information Risk) Monte Carlo Simulation Engine."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

from .distributions import (
    build_exceedance_curve,
    build_histogram,
    percentile,
    sample_lognormal,
    sample_pert,
    sample_poisson,
)
from .models import (
    ControlRosiAnalysis,
    EpssRecord,
    FairScenario,
    LognormalParams,
    PertParams,
    SimulationSummary,
)

# Guard rail on heavy-tailed lognormal draws (e.g., 50x median or $500M cap) to prevent floating outliers
DEFAULT_LOGNORMAL_CAP_USD = 500_000_000.0


def load_scenarios(path: str | Path) -> list[FairScenario]:
    """Load FAIR technical scenarios from JSON."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Scenarios file not found: {file_path}")

    raw_list = json.loads(file_path.read_text(encoding="utf-8"))
    scenarios: list[FairScenario] = []
    for item in raw_list:
        tef = PertParams(**item["tef_pert"])
        vuln = PertParams(**item["vulnerability_pert"])
        primary_mode = str(item.get("primary_loss_mode", "pert")).lower()
        primary_pert = (
            PertParams(**item["primary_loss_pert"]) if item.get("primary_loss_pert") else None
        )
        primary_lognorm = (
            LognormalParams(**item["primary_loss_lognormal"])
            if item.get("primary_loss_lognormal")
            else None
        )
        slef = PertParams(**item["secondary_loss_event_freq"])
        sec_pert = PertParams(**item["secondary_loss_pert"])

        scenarios.append(
            FairScenario(
                scenario_id=str(item["scenario_id"]),
                name=str(item["name"]),
                category=str(item["category"]),
                industry=str(item["industry"]),
                description=str(item["description"]),
                asset_at_risk=str(item["asset_at_risk"]),
                threat_community=str(item["threat_community"]),
                default_cves=list(item.get("default_cves", [])),
                tef_pert=tef,
                vulnerability_pert=vuln,
                primary_loss_mode=primary_mode,
                primary_loss_pert=primary_pert,
                primary_loss_lognormal=primary_lognorm,
                secondary_loss_event_freq=slef,
                secondary_loss_pert=sec_pert,
                risk_tolerance_usd=float(item.get("risk_tolerance_usd", 2_000_000.0)),
                base_year=int(item.get("base_year", 2024)),
                data_lineage=str(item.get("data_lineage", "")),
            )
        )
    return scenarios


def calibrate_vulnerability_from_epss(
    epss_records: list[EpssRecord],
    *,
    control_resistance: float = 0.35,
) -> PertParams:
    """Convert FIRST.org 30-day EPSS probabilities into a FAIR Vulnerability Beta-PERT band.

    Combines multiple CVEs in a stack via independent union probability:
        p_30d_combined = 1 - prod(1 - p_i)
    Annualizes to a 12-month exploitation window and discounts by internal Control Resistance
    (representing WAF/EDR/segmentation defense-in-depth).
    """
    if not epss_records:
        return PertParams(0.05, 0.20, 0.45)

    survival_30d = 1.0
    for rec in epss_records:
        p = min(max(rec.epss_probability, 0.0), 0.9999)
        survival_30d *= 1.0 - p
    p_30d_any = 1.0 - survival_30d

    # Annualized exploitation probability (12 thirty-day periods)
    p_annual_raw = 1.0 - ((1.0 - p_30d_any) ** 12)
    effective_mode = max(0.01, min(0.95, p_annual_raw * (1.0 - control_resistance)))
    v_min = round(max(0.005, effective_mode * 0.55), 4)
    v_mode = round(effective_mode, 4)
    v_max = round(min(0.98, max(v_mode + 0.05, effective_mode * 1.35)), 4)
    return PertParams(minimum=v_min, most_likely=v_mode, maximum=v_max)


def run_fair_simulation(
    scenario: FairScenario,
    *,
    iterations: int = 10_000,
    seed: int = 42,
    inflation_factor: float = 1.0,
    keep_raw_losses: bool = False,
) -> SimulationSummary:
    """Run a FAIR Monte Carlo simulation over `iterations` simulated years."""
    if iterations < 100:
        raise ValueError("iterations must be >= 100 for meaningful Monte Carlo quantiles.")
    if inflation_factor <= 0:
        raise ValueError("inflation_factor must be > 0.")

    scenario.tef_pert.validate("TEF")
    scenario.vulnerability_pert.validate("Vulnerability")
    scenario.secondary_loss_event_freq.validate("SLEF")
    scenario.secondary_loss_pert.validate("Secondary Loss")

    if scenario.primary_loss_mode == "lognormal":
        if scenario.primary_loss_lognormal is None:
            raise ValueError("primary_loss_lognormal must be set when primary_loss_mode='lognormal'.")
        scenario.primary_loss_lognormal.validate("Primary Loss Lognormal")
    else:
        if scenario.primary_loss_pert is None:
            raise ValueError("primary_loss_pert must be set when primary_loss_mode='pert'.")
        scenario.primary_loss_pert.validate("Primary Loss PERT")

    rng = random.Random(seed)
    annual_losses: list[float] = []
    total_events = 0
    total_primary = 0.0
    total_secondary = 0.0

    for _ in range(iterations):
        tef = max(0.0, sample_pert(rng, scenario.tef_pert))
        vuln = min(1.0, max(0.0, sample_pert(rng, scenario.vulnerability_pert)))
        lef_rate = tef * vuln
        num_events = sample_poisson(rng, lef_rate)
        total_events += num_events

        year_primary = 0.0
        year_secondary = 0.0
        for _ in range(num_events):
            if scenario.primary_loss_mode == "lognormal" and scenario.primary_loss_lognormal:
                p_loss = (
                    sample_lognormal(
                        rng, scenario.primary_loss_lognormal, max_cap=DEFAULT_LOGNORMAL_CAP_USD
                    )
                    * inflation_factor
                )
            else:
                assert scenario.primary_loss_pert is not None
                p_loss = max(0.0, sample_pert(rng, scenario.primary_loss_pert)) * inflation_factor
            year_primary += p_loss

            slef = min(1.0, max(0.0, sample_pert(rng, scenario.secondary_loss_event_freq)))
            if rng.random() < slef:
                s_loss = max(0.0, sample_pert(rng, scenario.secondary_loss_pert)) * inflation_factor
                year_secondary += s_loss

        total_primary += year_primary
        total_secondary += year_secondary
        annual_losses.append(year_primary + year_secondary)

    sorted_losses = sorted(annual_losses)
    p10_loss = percentile(sorted_losses, 10.0)
    eal = sum(sorted_losses) / iterations
    median_loss = percentile(sorted_losses, 50.0)
    var_90 = percentile(sorted_losses, 90.0)
    var_95 = percentile(sorted_losses, 95.0)
    var_99 = percentile(sorted_losses, 99.0)

    tail_95 = [x for x in sorted_losses if x >= var_95]
    cvar_95 = (sum(tail_95) / len(tail_95)) if tail_95 else var_95

    prob_any = sum(1 for x in sorted_losses if x > 0.0) / iterations
    prob_exceed_tol = (
        sum(1 for x in sorted_losses if x > scenario.risk_tolerance_usd) / iterations
    )

    return SimulationSummary(
        scenario_id=scenario.scenario_id,
        scenario_name=scenario.name,
        iterations=iterations,
        seed=seed,
        inflation_factor=round(inflation_factor, 4),
        p10_annual_loss=round(p10_loss, 2),
        expected_annual_loss=round(eal, 2),
        median_annual_loss=round(median_loss, 2),
        var_90=round(var_90, 2),
        var_95=round(var_95, 2),
        var_99=round(var_99, 2),
        cvar_95=round(cvar_95, 2),
        max_simulated_loss=round(sorted_losses[-1], 2),
        prob_any_loss=round(prob_any, 4),
        prob_exceed_tolerance=round(prob_exceed_tol, 4),
        risk_tolerance_usd=scenario.risk_tolerance_usd,
        mean_lef=round(total_events / iterations, 4),
        mean_primary_loss_annual=round(total_primary / iterations, 2),
        mean_secondary_loss_annual=round(total_secondary / iterations, 2),
        exceedance_curve=build_exceedance_curve(sorted_losses),
        histogram_bins=build_histogram(sorted_losses),
        annual_losses=annual_losses if keep_raw_losses else [],
    )


def evaluate_control_rosi(
    scenario: FairScenario,
    *,
    control_name: str,
    annual_control_cost_usd: float,
    tef_reduction_pct: float = 0.0,
    vulnerability_reduction_pct: float = 40.0,
    loss_magnitude_reduction_pct: float = 20.0,
    iterations: int = 10_000,
    seed: int = 42,
    inflation_factor: float = 1.0,
) -> tuple[SimulationSummary, SimulationSummary, ControlRosiAnalysis]:
    """Run paired baseline vs. mitigated FAIR simulations and compute ROSI."""
    baseline = run_fair_simulation(
        scenario, iterations=iterations, seed=seed, inflation_factor=inflation_factor
    )

    mitigated_scenario = copy.deepcopy(scenario)
    t_scale = max(0.05, 1.0 - (tef_reduction_pct / 100.0))
    v_scale = max(0.05, 1.0 - (vulnerability_reduction_pct / 100.0))
    l_scale = max(0.10, 1.0 - (loss_magnitude_reduction_pct / 100.0))

    tp = mitigated_scenario.tef_pert
    mitigated_scenario.tef_pert = PertParams(
        minimum=round(tp.minimum * t_scale, 4),
        most_likely=round(tp.most_likely * t_scale, 4),
        maximum=round(tp.maximum * t_scale, 4),
        confidence=tp.confidence,
    )

    vp = mitigated_scenario.vulnerability_pert
    mitigated_scenario.vulnerability_pert = PertParams(
        minimum=round(vp.minimum * v_scale, 4),
        most_likely=round(vp.most_likely * v_scale, 4),
        maximum=round(vp.maximum * v_scale, 4),
        confidence=vp.confidence,
    )

    if mitigated_scenario.primary_loss_pert is not None:
        pp = mitigated_scenario.primary_loss_pert
        mitigated_scenario.primary_loss_pert = PertParams(
            minimum=round(pp.minimum * l_scale, 2),
            most_likely=round(pp.most_likely * l_scale, 2),
            maximum=round(pp.maximum * l_scale, 2),
            confidence=pp.confidence,
        )
    if mitigated_scenario.primary_loss_lognormal is not None:
        import math

        lp = mitigated_scenario.primary_loss_lognormal
        # Scaling a lognormal variable by l_scale shifts mu by ln(l_scale)
        mitigated_scenario.primary_loss_lognormal = LognormalParams(
            mu=round(lp.mu + math.log(l_scale), 4),
            sigma=lp.sigma,
        )

    sp = mitigated_scenario.secondary_loss_pert
    mitigated_scenario.secondary_loss_pert = PertParams(
        minimum=round(sp.minimum * l_scale, 2),
        most_likely=round(sp.most_likely * l_scale, 2),
        maximum=round(sp.maximum * l_scale, 2),
        confidence=sp.confidence,
    )

    mitigated = run_fair_simulation(
        mitigated_scenario, iterations=iterations, seed=seed, inflation_factor=inflation_factor
    )

    risk_reduction = round(baseline.expected_annual_loss - mitigated.expected_annual_loss, 2)
    net_benefit = round(risk_reduction - annual_control_cost_usd, 2)
    rosi_pct = (
        round((net_benefit / annual_control_cost_usd) * 100.0, 1)
        if annual_control_cost_usd > 0
        else 0.0
    )

    analysis = ControlRosiAnalysis(
        control_name=control_name,
        annual_control_cost_usd=round(annual_control_cost_usd, 2),
        tef_reduction_pct=round(tef_reduction_pct, 1),
        vulnerability_reduction_pct=round(vulnerability_reduction_pct, 1),
        loss_magnitude_reduction_pct=round(loss_magnitude_reduction_pct, 1),
        baseline_eal=baseline.expected_annual_loss,
        mitigated_eal=mitigated.expected_annual_loss,
        annual_risk_reduction_usd=risk_reduction,
        net_annual_benefit_usd=net_benefit,
        rosi_pct=rosi_pct,
        baseline_var_95=baseline.var_95,
        mitigated_var_95=mitigated.var_95,
    )
    return baseline, mitigated, analysis
