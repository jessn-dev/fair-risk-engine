"""Typed domain models for the FAIR Monte Carlo Risk Quantification Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PertParams:
    """Beta-PERT three-point estimation parameters (min, most_likely, max)."""

    minimum: float
    most_likely: float
    maximum: float
    confidence: float = 4.0  # Standard PERT shape parameter (lambda = 4)

    def validate(self, label: str = "PERT") -> None:
        if not (self.minimum <= self.most_likely <= self.maximum):
            raise ValueError(
                f"{label} requires minimum <= most_likely <= maximum; "
                f"got ({self.minimum}, {self.most_likely}, {self.maximum})."
            )
        if self.confidence <= 0:
            raise ValueError(f"{label} confidence (lambda) must be > 0.")


@dataclass(frozen=True)
class LognormalParams:
    """Lognormal distribution parameters (natural-log mu and sigma)."""

    mu: float
    sigma: float

    def validate(self, label: str = "Lognormal") -> None:
        if self.sigma < 0:
            raise ValueError(f"{label} sigma must be >= 0; got {self.sigma}.")


@dataclass
class FairScenario:
    """Complete FAIR risk scenario specification.

    FAIR taxonomy hierarchy:
      Loss Event Frequency (LEF) = Threat Event Frequency (TEF) x Vulnerability (Susceptibility)
      Loss Magnitude (LM)        = Primary Loss + (Secondary Loss Event Frequency x Secondary Loss Magnitude)
    """

    scenario_id: str
    name: str
    category: str  # e.g., Data Breach, Ransomware, Cloud API Compromise, Insider Threat
    industry: str  # Healthcare, Financial Services, Technology, Retail, General
    description: str
    asset_at_risk: str
    threat_community: str
    default_cves: list[str]
    # Frequency inputs
    tef_pert: PertParams  # Threat events per year
    vulnerability_pert: PertParams  # Susceptibility probability in [0, 1]
    # Primary loss inputs (USD per loss event)
    primary_loss_mode: str  # "pert" | "lognormal"
    primary_loss_pert: PertParams | None = None
    primary_loss_lognormal: LognormalParams | None = None
    # Secondary loss inputs (regulatory fines, notification, reputation, litigation)
    secondary_loss_event_freq: PertParams = field(
        default_factory=lambda: PertParams(0.2, 0.5, 0.85)
    )
    secondary_loss_pert: PertParams = field(
        default_factory=lambda: PertParams(100_000.0, 450_000.0, 2_500_000.0)
    )
    # Optional business risk tolerance / appetite threshold (USD/year)
    risk_tolerance_usd: float = 2_000_000.0
    # Calibration provenance
    base_year: int = 2024
    data_lineage: str = "Calibrated from VCDB, HHS OCR, and Cyentia IRIS benchmarks."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SimulationSummary:
    """Statistical summary and probability curves from a FAIR Monte Carlo run."""

    scenario_id: str
    scenario_name: str
    iterations: int
    seed: int
    inflation_factor: float
    # Core executive risk metrics (USD / year)
    p10_annual_loss: float  # 10th percentile (Best Case)
    expected_annual_loss: float  # Mean ALE (EAL)
    median_annual_loss: float  # P50 ALE
    var_90: float  # 90th percentile Value at Risk (1-in-10 year loss)
    var_95: float  # 95th percentile Value at Risk (1-in-20 year loss)
    var_99: float  # 99th percentile Value at Risk (1-in-100 year loss)
    cvar_95: float  # Conditional VaR (Expected Shortfall above P95)
    max_simulated_loss: float
    prob_any_loss: float  # P(ALE > 0)
    prob_exceed_tolerance: float  # P(ALE > risk_tolerance_usd)
    risk_tolerance_usd: float
    # Event frequency & component breakdowns
    mean_lef: float  # Mean annual loss events
    mean_primary_loss_annual: float
    mean_secondary_loss_annual: float
    # Curve payloads for plotting
    exceedance_curve: list[dict[str, float]]  # [{"loss_usd": ..., "exceedance_prob": ...}]
    histogram_bins: list[dict[str, float]]  # [{"bin_start": ..., "bin_end": ..., "count": ..., "pct": ...}]
    # Raw annual losses (kept optional / excluded from compact JSON exports)
    annual_losses: list[float] = field(default_factory=list, repr=False)

    def to_report_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("annual_losses", None)
        return data


@dataclass
class ControlRosiAnalysis:
    """Return on Security Investment (ROSI) comparison for a proposed security control."""

    control_name: str
    annual_control_cost_usd: float
    tef_reduction_pct: float
    vulnerability_reduction_pct: float
    loss_magnitude_reduction_pct: float
    baseline_eal: float
    mitigated_eal: float
    annual_risk_reduction_usd: float
    net_annual_benefit_usd: float
    rosi_pct: float
    baseline_var_95: float
    mitigated_var_95: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpssRecord:
    """Exploit Prediction Scoring System (FIRST.org) telemetry for a CVE."""

    cve_id: str
    epss_probability: float  # 30-day exploitation probability [0, 1]
    percentile: float  # Relative rank [0, 1]
    date: str


@dataclass
class SecIncidentFiling:
    """Summary of a public company SEC Form 8-K (Item 1.05) cybersecurity disclosure."""

    entity_name: str
    cik: str
    form: str
    filed_date: str
    adsh: str
    url: str


@dataclass
class EmpiricalPrior:
    """Calibrated distribution statistics extracted from real incident records."""

    group_key: str
    sample_size: int
    p10_records: float
    p50_records: float
    p90_records: float
    lognormal_mu: float
    lognormal_sigma: float
    estimated_cost_per_record_usd: float
    pert_loss_usd: PertParams
    lognormal_loss_usd: LognormalParams
    source: str
