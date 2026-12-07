"""Interactive Streamlit Web App for the Monte Carlo Risk Quantification Engine (FAIR Model).

Run locally:
    streamlit run app.py

Or host serverless on GitHub Pages via Stlite (index.html).
"""

from __future__ import annotations

import copy
import html
import json
import sys
import time
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from src.data_feeds import fetch_epss, fetch_fred_cpi_multiplier, fetch_sec_8k_cyber_filings
from src.fair_engine import (
    calibrate_vulnerability_from_epss,
    evaluate_control_rosi,
    load_scenarios,
    run_fair_simulation,
)
from src.models import EpssRecord, FairScenario, LognormalParams, PertParams
from src.reporting import fmt_usd, render_executive_html

BASE_DIR = Path(__file__).resolve().parent
SCENARIOS_PATH = BASE_DIR / "data" / "scenarios.json"
PRIORS_PATH = BASE_DIR / "data" / "calibrated_priors.json"
IRIS_PATH = BASE_DIR / "data" / "cyentia_iris_benchmarks.json"
IS_BROWSER_WASM = sys.platform == "emscripten"


@st.cache_data(ttl=1800)
def load_calibrated_priors_cached() -> dict[str, Any]:
    if not PRIORS_PATH.exists():
        return {}
    return json.loads(PRIORS_PATH.read_text(encoding="utf-8"))


@st.cache_data(ttl=1800, show_spinner="Querying FIRST.org EPSS API...")
def query_epss_cached(cves_tuple: tuple[str, ...], live: bool) -> tuple[list[EpssRecord], str | None]:
    priors = load_calibrated_priors_cached()
    cached_map = priors.get("epss_scores", {})

    if not live or IS_BROWSER_WASM:
        found = [EpssRecord(**cached_map[c]) for c in cves_tuple if c in cached_map]
        return found, None

    try:
        return fetch_epss(list(cves_tuple)), None
    except Exception as exc:
        fallback = [EpssRecord(**cached_map[c]) for c in cves_tuple if c in cached_map]
        return fallback, f"Live EPSS query fell back to cached priors: {exc}"


@st.cache_data(ttl=3600, show_spinner="Fetching live FRED CPIAUCSL inflation series...")
def query_fred_cpi_cached(base_year: int, live: bool) -> tuple[float, dict[str, Any]]:
    priors = load_calibrated_priors_cached()
    cached_meta = priors.get("fred_cpi", {"inflation_factor": 1.0, "base_year": base_year})

    if not live or IS_BROWSER_WASM:
        return float(cached_meta.get("inflation_factor", 1.0)), cached_meta

    try:
        return fetch_fred_cpi_multiplier(base_year=base_year)
    except Exception:
        return float(cached_meta.get("inflation_factor", 1.0)), cached_meta


@st.cache_data(ttl=3600)
def query_sec_filings_cached(live: bool) -> list[dict[str, Any]]:
    priors = load_calibrated_priors_cached()
    cached = priors.get("sec_8k_cyber_filings", [])
    if not live or IS_BROWSER_WASM:
        return cached
    try:
        from dataclasses import asdict

        return [asdict(f) for f in fetch_sec_8k_cyber_filings(limit=8)]
    except Exception:
        return cached


def _build_lec_chart(summary_list: list[tuple[str, Any]], tolerance_usd: float) -> alt.Chart:
    rows = []
    for label, summary in summary_list:
        for pt in summary.exceedance_curve:
            rows.append(
                {
                    "scenario": label,
                    "loss_m": round(pt["loss_usd"] / 1_000_000.0, 4),
                    "exceed_pct": round(pt["exceedance_prob"] * 100.0, 2),
                }
            )
    df_lec = pd.DataFrame(rows)
    base_line = (
        alt.Chart(df_lec)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("loss_m:Q", title="Annualized Loss Exposure ($ Millions)"),
            y=alt.Y(
                "exceed_pct:Q",
                title="Probability of Exceeding Loss (%)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            color=alt.Color("scenario:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[
                alt.Tooltip("scenario:N", title="Scenario"),
                alt.Tooltip("loss_m:Q", title="Loss ($M)", format="$.2f"),
                alt.Tooltip("exceed_pct:Q", title="Exceedance Prob (%)", format=".1f"),
            ],
        )
        .properties(height=340)
    )

    tol_df = pd.DataFrame(
        [{"tol_m": round(tolerance_usd / 1_000_000.0, 4), "label": f"Risk Tolerance ({fmt_usd(tolerance_usd)})"}]
    )
    tol_rule = (
        alt.Chart(tol_df)
        .mark_rule(color="#f97316", strokeDash=[6, 4], strokeWidth=2)
        .encode(x="tol_m:Q")
    )
    return (base_line + tol_rule).interactive()


def _build_histogram_chart(summary: Any) -> alt.Chart:
    rows = [
        {
            "bin_start_m": round(b["bin_start"] / 1_000_000.0, 4),
            "bin_end_m": round(b["bin_end"] / 1_000_000.0, 4),
            "range_label": f"{fmt_usd(b['bin_start'])} – {fmt_usd(b['bin_end'])}",
            "pct": float(b["pct"]),
            "count": int(b["count"]),
        }
        for b in summary.histogram_bins
    ]
    df_hist = pd.DataFrame(rows)
    return (
        alt.Chart(df_hist)
        .mark_rect(color="#818cf8", stroke="#0f172a", strokeWidth=1, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "bin_start_m:Q",
                title="Simulated Annual Loss ($ Millions, capped at P98)",
            ),
            x2=alt.X2("bin_end_m:Q"),
            y=alt.Y("pct:Q", title="Frequency (% of Simulated Years)"),
            y2=alt.datum(0),
            tooltip=[
                alt.Tooltip("range_label:N", title="Loss Bucket"),
                alt.Tooltip("pct:Q", title="Frequency (%)", format=".2f"),
                alt.Tooltip("count:Q", title="Simulated Years", format=","),
            ],
        )
        .properties(height=340)
        .interactive()
    )


def _build_roi_comparison_bar_chart(baseline: Any, mitigated: Any) -> alt.Chart:
    """Side-by-side grouped bar chart comparing Inherent Risk vs. Residual Risk."""
    metrics = [
        ("10th Pct (Best Case)", baseline.p10_annual_loss, mitigated.p10_annual_loss),
        ("Expected Annual Loss (ALE)", baseline.expected_annual_loss, mitigated.expected_annual_loss),
        ("90% VaR (1-in-10 yr)", baseline.var_90, mitigated.var_90),
        ("95% VaR (Tail Risk)", baseline.var_95, mitigated.var_95),
    ]
    rows = []
    for label, inh, res in metrics:
        rows.append({"metric": label, "risk_state": "Inherent Risk (Before Controls)", "loss_m": round(inh / 1_000_000.0, 4), "formatted": fmt_usd(inh)})
        rows.append({"metric": label, "risk_state": "Residual Risk (After Control)", "loss_m": round(res / 1_000_000.0, 4), "formatted": fmt_usd(res)})

    df_bar = pd.DataFrame(rows)
    order = [m[0] for m in metrics]
    return (
        alt.Chart(df_bar)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("metric:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("risk_state:N"),
            y=alt.Y("loss_m:Q", title="Annualized Financial Loss ($ Millions)"),
            color=alt.Color(
                "risk_state:N",
                scale=alt.Scale(
                    domain=["Inherent Risk (Before Controls)", "Residual Risk (After Control)"],
                    range=["#f87171", "#34d399"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("risk_state:N", title="State"),
                alt.Tooltip("formatted:N", title="Annualized Loss"),
            ],
        )
        .properties(height=340)
    )


def _show_loading_overlay(placeholder: Any, title: str, subtitle: str) -> None:
    """Render a full-viewport translucent loading screen while parameters are being processed."""
    placeholder.markdown(
        f"""
        <style>
        @keyframes fair-spin {{
          0% {{ transform: rotate(0deg); }}
          100% {{ transform: rotate(360deg); }}
        }}
        .fair-loading-backdrop {{
          position: fixed;
          inset: 0;
          z-index: 999999;
          background: rgba(15, 23, 42, 0.72);
          backdrop-filter: blur(4px);
          display: flex;
          align-items: center;
          justify-content: center;
        }}
        .fair-loading-card {{
          background: #1e293b;
          border: 1px solid #38bdf8;
          border-radius: 14px;
          padding: 1.75rem 2.25rem;
          text-align: center;
          box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
          max-width: 440px;
        }}
        .fair-spinner {{
          width: 44px;
          height: 44px;
          border: 4px solid rgba(56, 189, 248, 0.25);
          border-top-color: #38bdf8;
          border-radius: 50%;
          animation: fair-spin 0.8s linear infinite;
          margin: 0 auto 1rem auto;
        }}
        .fair-loading-title {{
          color: #f8fafc;
          font-size: 1.05rem;
          font-weight: 700;
          margin-bottom: 0.35rem;
        }}
        .fair-loading-sub {{
          color: #94a3b8;
          font-size: 0.88rem;
        }}
        </style>
        <div class="fair-loading-backdrop">
          <div class="fair-loading-card">
            <div class="fair-spinner"></div>
            <div class="fair-loading-title">{html.escape(title)}</div>
            <div class="fair-loading-sub">{html.escape(subtitle)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    time.sleep(0.05)


def main() -> None:
    st.set_page_config(
        page_title="FAIR Monte Carlo Risk Quantification Engine",
        page_icon="📉",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("📉 Monte Carlo Cyber Risk Quantification Engine (FAIR Model)")
    st.caption(
        "Empirical Factor Analysis of Information Risk (FAIR) simulator calibrated with VCDB, "
        "HHS OCR Breach Portal, Cyentia IRIS lognormal benchmarks, FIRST.org EPSS, FRED CPI, and SEC EDGAR 8-K Item 1.05 filings."
    )

    scenarios = load_scenarios(SCENARIOS_PATH)
    priors = load_calibrated_priors_cached()
    iris_benchmarks = json.loads(IRIS_PATH.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Sidebar: Scenario Selection, Live API Calibration & FAIR Inputs
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("🎯 Scenario & Calibration")

        scenario_map = {f"{s.scenario_id} — {s.name}": s for s in scenarios}
        selected_label = st.selectbox("Technical Risk Scenario", list(scenario_map.keys()), index=0)
        scenario: FairScenario = copy.deepcopy(scenario_map[selected_label])

        live_api_mode = False
        if IS_BROWSER_WASM:
            st.caption(
                f"🌐 Serverless Stlite mode (calibrated snapshot: `{priors.get('calibrated_at', 'bundled')}`)."
            )
        else:
            live_api_mode = st.toggle("Enable Live Public APIs (EPSS / FRED / SEC)", value=True)

        st.divider()
        st.subheader("1. FIRST.org EPSS Susceptibility")
        use_epss = st.checkbox("Calibrate Vulnerability from EPSS CVEs", value=True)
        cve_text = st.text_input(
            "Stack CVE(s) (comma-separated)",
            value=", ".join(scenario.default_cves),
            help="Queries FIRST.org EPSS API for empirical 30-day exploitation probabilities.",
        )
        control_resistance = st.slider(
            "Defense-in-Depth Control Resistance",
            0.0,
            0.90,
            0.40,
            0.05,
            help="Discount factor representing WAF, EDR, segmentation, and patching resistance.",
        )

        cve_list = tuple(c.strip().upper() for c in cve_text.split(",") if c.strip())
        epss_records, epss_warn = query_epss_cached(cve_list, live=live_api_mode) if use_epss else ([], None)
        if epss_warn:
            st.caption(f"⚠️ {epss_warn}")

        if use_epss and epss_records:
            scenario.vulnerability_pert = calibrate_vulnerability_from_epss(
                epss_records, control_resistance=control_resistance
            )
            max_epss = max(r.epss_probability for r in epss_records)
            st.success(
                f"EPSS calibrated ({len(epss_records)} CVE): Peak 30d EPSS **{max_epss * 100:.1f}%** → "
                f"FAIR Vuln mode **{scenario.vulnerability_pert.most_likely * 100:.1f}%**"
            )

        st.divider()
        st.subheader("2. FRED CPI Inflation Adjustment")
        use_cpi = st.checkbox("Adjust Loss Dollars via Live FRED CPI", value=True)
        if use_cpi:
            inflation_factor, fred_meta = query_fred_cpi_cached(scenario.base_year, live=live_api_mode)
            st.caption(
                f"CPIAUCSL ({fred_meta.get('base_year', 2024)} → {fred_meta.get('latest_date', 'latest')}): "
                f"**{inflation_factor:.4f}x**"
            )
        else:
            inflation_factor = 1.0

        st.divider()
        st.subheader("3. FAIR Variable Tuning")
        with st.expander("Threat Event Frequency (TEF / yr)", expanded=False):
            tef_min = st.number_input("TEF Min", 0.1, 100.0, float(scenario.tef_pert.minimum), 0.5)
            tef_mode = st.number_input("TEF Most Likely", tef_min, 200.0, max(tef_min, float(scenario.tef_pert.most_likely)), 0.5)
            tef_max = st.number_input("TEF Max", tef_mode, 500.0, max(tef_mode, float(scenario.tef_pert.maximum)), 1.0)
            scenario.tef_pert = PertParams(tef_min, tef_mode, tef_max)

        with st.expander("Vulnerability / Susceptibility [0-1]", expanded=False):
            v_min = st.slider("Vuln Min", 0.005, 0.90, float(scenario.vulnerability_pert.minimum), 0.01)
            v_mode = st.slider("Vuln Most Likely", v_min, 0.95, max(v_min, float(scenario.vulnerability_pert.most_likely)), 0.01)
            v_max = st.slider("Vuln Max", v_mode, 0.99, max(v_mode, float(scenario.vulnerability_pert.maximum)), 0.01)
            scenario.vulnerability_pert = PertParams(v_min, v_mode, v_max)

        with st.expander("Primary & Secondary Loss Magnitude", expanded=False):
            loss_mode = st.radio(
                "Primary Loss Distribution",
                options=("lognormal", "pert"),
                index=0 if scenario.primary_loss_mode == "lognormal" else 1,
            )
            scenario.primary_loss_mode = loss_mode
            if loss_mode == "lognormal":
                iris_bands = list(iris_benchmarks["by_revenue_band"].keys())
                preset_band = st.selectbox("Cyentia IRIS Benchmark Preset (optional)", ["Scenario Default"] + iris_bands)
                if preset_band != "Scenario Default":
                    b = iris_benchmarks["by_revenue_band"][preset_band]
                    default_mu, default_sigma = float(b["lognormal_mu"]), float(b["lognormal_sigma"])
                elif scenario.primary_loss_lognormal:
                    default_mu = float(scenario.primary_loss_lognormal.mu)
                    default_sigma = float(scenario.primary_loss_lognormal.sigma)
                else:
                    default_mu, default_sigma = 13.2, 1.2
                mu_val = st.slider("Lognormal μ (ln USD)", 9.0, 17.0, default_mu, 0.05)
                sigma_val = st.slider("Lognormal σ (tail heaviness)", 0.3, 2.2, default_sigma, 0.05)
                scenario.primary_loss_lognormal = LognormalParams(mu_val, sigma_val)
            else:
                pp = scenario.primary_loss_pert or PertParams(250_000.0, 1_000_000.0, 5_000_000.0)
                p_min = st.number_input("Primary Loss Min ($)", 10_000.0, 50_000_000.0, float(pp.minimum), 50_000.0)
                p_mode = st.number_input("Primary Loss Most Likely ($)", p_min, 100_000_000.0, max(p_min, float(pp.most_likely)), 100_000.0)
                p_max = st.number_input("Primary Loss Max ($)", p_mode, 250_000_000.0, max(p_mode, float(pp.maximum)), 250_000.0)
                scenario.primary_loss_pert = PertParams(p_min, p_mode, p_max)

            tol_usd = st.number_input(
                "Organization Risk Tolerance ($/yr)",
                100_000.0,
                100_000_000.0,
                float(scenario.risk_tolerance_usd),
                250_000.0,
            )
            scenario.risk_tolerance_usd = tol_usd

        st.divider()
        st.subheader("4. Monte Carlo Parameters")
        iterations = st.slider("Simulated Years (Iterations)", 2_000, 25_000, 10_000, 1_000)
        seed = int(st.number_input("Random Seed", 1, 99999, 42, 1))

    # ------------------------------------------------------------------
    # Execute FAIR Monte Carlo Simulation (with visible loading screen)
    # ------------------------------------------------------------------
    loading_overlay = st.empty()
    _show_loading_overlay(
        loading_overlay,
        "Processing Submitted Parameters…",
        f"Running {iterations:,} FAIR Monte Carlo trials for {scenario.name} (CPI {inflation_factor:.3f}x).",
    )
    t_start = time.perf_counter()
    try:
        summary = run_fair_simulation(
            scenario,
            iterations=iterations,
            seed=seed,
            inflation_factor=inflation_factor,
        )
    finally:
        loading_overlay.empty()
    sim_elapsed = time.perf_counter() - t_start

    param_sig = json.dumps(
        {
            "scenario": scenario.to_dict(),
            "iterations": iterations,
            "seed": seed,
            "cpi": inflation_factor,
        },
        sort_keys=True,
    )
    if st.session_state.get("last_param_sig") and st.session_state["last_param_sig"] != param_sig:
        st.toast(f"Simulation updated ({iterations:,} trials in {sim_elapsed:.2f}s)", icon="✅")
    st.session_state["last_param_sig"] = param_sig

    st.caption(
        f"✅ **Parameters processed** — {iterations:,} Monte Carlo years simulated in `{sim_elapsed:.2f}s` "
        f"(Seed `{seed}` · CPI `{inflation_factor:.4f}x` · Primary Loss `{scenario.primary_loss_mode.upper()}`)"
    )

    st.info(
        f"**{scenario.name}** (`{scenario.industry}` · Asset: *{scenario.asset_at_risk}*) — "
        f"{scenario.description}\n\n"
        f"**Data Lineage:** {scenario.data_lineage}"
    )

    # ------------------------------------------------------------------
    # Executive KPI Row (10th Percentile, Mean ALE, 95th Percentile VaR, Tolerance)
    # ------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "10th Percentile (Best Case)",
        fmt_usd(summary.p10_annual_loss),
        f"Median (P50): {fmt_usd(summary.median_annual_loss)}",
    )
    k2.metric(
        "Mean / Expected Annual Loss (ALE)",
        fmt_usd(summary.expected_annual_loss),
        f"Mean LEF: {summary.mean_lef:.2f} events/yr",
    )
    k3.metric(
        "95th Percentile (VaR / Tail Risk)",
        fmt_usd(summary.var_95),
        f"Tail CVaR 95%: {fmt_usd(summary.cvar_95)}",
        delta_color="inverse",
    )
    k4.metric(
        f"P(Loss > {fmt_usd(scenario.risk_tolerance_usd)} Tolerance)",
        f"{summary.prob_exceed_tolerance * 100:.1f}%",
        f"90% VaR: {fmt_usd(summary.var_90)}",
        delta_color="inverse",
    )

    # ------------------------------------------------------------------
    # Interactive Tabs
    # ------------------------------------------------------------------
    tab_charts, tab_rosi, tab_lineage, tab_export = st.tabs(
        [
            "📊 Loss Exceedance Curve & Distribution",
            "💰 Control ROI Comparator ('What-If')",
            "🔬 Empirical Data Lineage & Live Feeds",
            "📄 Executive Report Export",
        ]
    )

    with tab_charts:
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Loss Exceedance Curve (LEC)")
            st.caption("Probability (Y-axis) of losing at least $X (X-axis) in a given year. Dashed orange line = Risk Tolerance.")
            st.altair_chart(_build_lec_chart([("Inherent Risk (Baseline)", summary)], scenario.risk_tolerance_usd), use_container_width=True)
        with c_right:
            st.subheader("Annualized Loss Distribution")
            st.caption("Histogram of simulated annual loss outcomes across all Monte Carlo years (capped at P98 for readability).")
            st.altair_chart(_build_histogram_chart(summary), use_container_width=True)

        st.subheader("Primary vs. Secondary Loss Attribution & Executive Quantiles")
        breakdown_df = pd.DataFrame(
            [
                {"Metric": "10th Percentile (Best Case Annual Loss)", "USD": fmt_usd(summary.p10_annual_loss), "Share": "P10"},
                {"Metric": "Primary Loss (Expected Annual)", "USD": fmt_usd(summary.mean_primary_loss_annual), "Share": f"{(summary.mean_primary_loss_annual / max(summary.expected_annual_loss, 1)) * 100:.1f}%"},
                {"Metric": "Secondary Loss — Fines / Notification / Legal (Expected Annual)", "USD": fmt_usd(summary.mean_secondary_loss_annual), "Share": f"{(summary.mean_secondary_loss_annual / max(summary.expected_annual_loss, 1)) * 100:.1f}%"},
                {"Metric": "Mean / Expected Annual Loss (ALE)", "USD": fmt_usd(summary.expected_annual_loss), "Share": "Mean"},
                {"Metric": "90% VaR (1-in-10 Year Severe Loss)", "USD": fmt_usd(summary.var_90), "Share": "P90"},
                {"Metric": "95% VaR (1-in-20 Year Tail Risk)", "USD": fmt_usd(summary.var_95), "Share": "P95"},
                {"Metric": "99% VaR (1-in-100 Year Catastrophic Loss)", "USD": fmt_usd(summary.var_99), "Share": "P99"},
                {"Metric": "Conditional VaR 95% (Expected Shortfall in Worst 5% Years)", "USD": fmt_usd(summary.cvar_95), "Share": "Tail Mean"},
            ]
        )
        st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

    with tab_rosi:
        st.subheader("Control ROI Comparator — Inherent Risk vs. Residual Risk")
        st.caption(
            'Test "what-if" security investments interactively (e.g., "If we spend $150K on MFA and reduce Threat Event Frequency by 40%, how much does ALE drop?").'
        )

        preset_controls = {
            "Phishing-Resistant MFA ($150K · -40% TEF / -35% Vuln)": ("Phishing-Resistant MFA", 150_000.0, 40.0, 35.0, 0.0),
            "Immutable Backups + Zero-Trust Segmentation ($350K)": ("Immutable Backups + Zero-Trust", 350_000.0, 20.0, 35.0, 45.0),
            "DB Activity Monitoring + Field Tokenization ($220K)": ("DB Monitoring + Tokenization", 220_000.0, 10.0, 40.0, 35.0),
            "Custom Control Investment": ("Custom Security Control", 200_000.0, 30.0, 30.0, 20.0),
        }
        chosen_preset = st.selectbox("Quick Control Preset", list(preset_controls.keys()), index=0)
        p_name, p_cost, p_tef, p_vuln, p_mag = preset_controls[chosen_preset]

        r1, r2, r3, r4, r5 = st.columns(5)
        ctrl_name = r1.text_input("Control Initiative", value=p_name)
        ctrl_cost = r2.number_input("Annual Control Cost ($)", 10_000.0, 10_000_000.0, float(p_cost), 25_000.0)
        tef_red = r3.slider("Threat Event Freq. Reduction (%)", 0.0, 85.0, float(p_tef), 5.0)
        vuln_red = r4.slider("Vulnerability Reduction (%)", 0.0, 85.0, float(p_vuln), 5.0)
        mag_red = r5.slider("Loss Magnitude Reduction (%)", 0.0, 80.0, float(p_mag), 5.0)

        roi_overlay = st.empty()
        _show_loading_overlay(
            roi_overlay,
            "Simulating Control ROI ('What-If')…",
            f"Comparing Inherent vs. Residual Risk for {ctrl_name} ({iterations:,} paired trials).",
        )
        t_roi = time.perf_counter()
        try:
            base_sim, mit_sim, rosi = evaluate_control_rosi(
                scenario,
                control_name=ctrl_name,
                annual_control_cost_usd=ctrl_cost,
                tef_reduction_pct=tef_red,
                vulnerability_reduction_pct=vuln_red,
                loss_magnitude_reduction_pct=mag_red,
                iterations=iterations,
                seed=seed,
                inflation_factor=inflation_factor,
            )
        finally:
            roi_overlay.empty()
        roi_elapsed = time.perf_counter() - t_roi

        roi_sig = (ctrl_name, ctrl_cost, tef_red, vuln_red, mag_red)
        if st.session_state.get("last_roi_sig") and st.session_state["last_roi_sig"] != roi_sig:
            st.toast(f"Control ROI recalculated in {roi_elapsed:.2f}s (ROSI {rosi.rosi_pct:+.1f}%)", icon="💰")
        st.session_state["last_roi_sig"] = roi_sig

        drop_pct = (
            (rosi.annual_risk_reduction_usd / rosi.baseline_eal) * 100.0
            if rosi.baseline_eal > 0
            else 0.0
        )
        def _md_usd(val: float) -> str:
            return fmt_usd(val).replace("$", r"\$")

        st.success(
            f"**Executive Takeaway:** Investing **{_md_usd(rosi.annual_control_cost_usd)}/yr** in **{ctrl_name}** "
            f"reduces Expected Annual Loss (ALE) from **{_md_usd(rosi.baseline_eal)}** to **{_md_usd(rosi.mitigated_eal)}** "
            f"(**-{_md_usd(rosi.annual_risk_reduction_usd)}/yr**, or **-{drop_pct:.1f}%**) — delivering a **{rosi.rosi_pct:+.1f}% ROSI**."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Inherent ALE (Before)", fmt_usd(rosi.baseline_eal))
        m2.metric("Residual ALE (After)", fmt_usd(rosi.mitigated_eal), f"-{fmt_usd(rosi.annual_risk_reduction_usd)}")
        m3.metric("Net Annual Benefit", fmt_usd(rosi.net_annual_benefit_usd), f"Cost: {fmt_usd(rosi.annual_control_cost_usd)}")
        m4.metric("Return on Security Investment (ROSI)", f"{rosi.rosi_pct:+.1f}%", f"95% VaR: {fmt_usd(rosi.mitigated_var_95)}")

        rc_left, rc_right = st.columns(2)
        with rc_left:
            st.markdown("#### Side-by-Side: Inherent Risk vs. Residual Risk")
            st.altair_chart(_build_roi_comparison_bar_chart(base_sim, mit_sim), use_container_width=True)
        with rc_right:
            st.markdown("#### Loss Exceedance Curve Shift (Before vs. After)")
            st.altair_chart(
                _build_lec_chart(
                    [("Inherent Risk (Before)", base_sim), (f"Residual Risk ({ctrl_name[:24]})", mit_sim)],
                    scenario.risk_tolerance_usd,
                ),
                use_container_width=True,
            )

    with tab_lineage:
        st.subheader("1. Empirical Industry Priors (VCDB + HHS OCR Wall of Shame + Cyentia IRIS)")
        ind_priors = priors.get("industry_priors", {})
        if ind_priors:
            prior_rows = [
                {
                    "Industry": k,
                    "Sample Size (n)": v["sample_size"],
                    "P10 Records": f"{v['p10_records']:,.0f}",
                    "P50 Median Records": f"{v['p50_records']:,.0f}",
                    "P90 Records": f"{v['p90_records']:,.0f}",
                    "Fitted Loss μ (ln USD)": v["lognormal_loss_usd"]["mu"],
                    "Fitted Loss σ": v["lognormal_loss_usd"]["sigma"],
                    "PERT Most Likely Loss": fmt_usd(v["pert_loss_usd"]["most_likely"]),
                    "Sources": v["source"],
                }
                for k, v in ind_priors.items()
            ]
            st.dataframe(pd.DataFrame(prior_rows), use_container_width=True, hide_index=True)

        c_epss, c_sec = st.columns(2)
        with c_epss:
            st.subheader("2. FIRST.org EPSS Live CVE Telemetry")
            if epss_records:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "CVE ID": r.cve_id,
                                "30-Day Exploit Prob.": f"{r.epss_probability * 100:.2f}%",
                                "EPSS Percentile": f"{r.percentile * 100:.2f}%",
                                "Model Date": r.date,
                            }
                            for r in epss_records
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Enable EPSS calibration in the sidebar to view CVE exploitation probabilities.")

        with c_sec:
            st.subheader("3. SEC EDGAR Form 8-K (Item 1.05) Cyber Filings")
            sec_filings = query_sec_filings_cached(live=live_api_mode)
            if sec_filings:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Registrant": f["entity_name"],
                                "Filed Date": f["filed_date"],
                                "Form": f["form"],
                                "EDGAR URL": f["url"],
                            }
                            for f in sec_filings
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    with tab_export:
        st.subheader("Export Board-Ready Executive Report")
        html_report = render_executive_html(
            [summary],
            rosi_results=[rosi],
            calibration_meta=priors,
        )
        json_payload = json.dumps(
            {
                "scenario": scenario.to_dict(),
                "simulation": summary.to_report_dict(),
                "rosi": rosi.to_dict(),
            },
            indent=2,
        )
        md_summary = (
            f"# FAIR Executive Risk Brief — {scenario.name}\n\n"
            f"- **10th Percentile (Best Case):** {fmt_usd(summary.p10_annual_loss)}\n"
            f"- **Mean / Expected Annual Loss (ALE):** {fmt_usd(summary.expected_annual_loss)}\n"
            f"- **Median Annual Loss (P50):** {fmt_usd(summary.median_annual_loss)}\n"
            f"- **90% VaR (1-in-10 yr):** {fmt_usd(summary.var_90)}\n"
            f"- **95% VaR (Tail Risk / 1-in-20 yr):** {fmt_usd(summary.var_95)}\n"
            f"- **Tail CVaR 95%:** {fmt_usd(summary.cvar_95)}\n"
            f"- **P(Exceeding {fmt_usd(scenario.risk_tolerance_usd)} Tolerance):** {summary.prob_exceed_tolerance * 100:.1f}%\n"
            f"- **Proposed Control ROSI ({rosi.control_name}):** {rosi.rosi_pct:+.1f}% "
            f"(Risk Reduction: {fmt_usd(rosi.annual_risk_reduction_usd)} vs. Cost: {fmt_usd(rosi.annual_control_cost_usd)})\n"
        )

        e1, e2, e3 = st.columns(3)
        e1.download_button(
            "📥 Download Executive HTML Report (with SVG Charts)",
            data=html_report,
            file_name=f"fair_report_{scenario.scenario_id.lower()}.html",
            mime="text/html",
            type="primary",
            use_container_width=True,
        )
        e2.download_button(
            "📥 Download Markdown Executive Brief",
            data=md_summary,
            file_name=f"fair_brief_{scenario.scenario_id.lower()}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        e3.download_button(
            "📥 Download Simulation JSON Payload",
            data=json_payload,
            file_name=f"fair_simulation_{scenario.scenario_id.lower()}.json",
            mime="application/json",
            use_container_width=True,
        )
        st.markdown(md_summary)


if __name__ == "__main__":
    main()
