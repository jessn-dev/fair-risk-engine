"""Executive HTML (with embedded SVG charts), Markdown, and JSON reporting for FAIR results."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import ControlRosiAnalysis, SimulationSummary


def fmt_usd(amount: float) -> str:
    """Format a USD dollar figure concisely for executive dashboards."""
    abs_val = abs(amount)
    sign = "-" if amount < 0 else ""
    if abs_val >= 1_000_000_000:
        return f"{sign}${abs_val / 1_000_000_000:.2f}B"
    if abs_val >= 1_000_000:
        return f"{sign}${abs_val / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"{sign}${abs_val / 1_000:.1f}K"
    return f"{sign}${abs_val:,.0f}"


def render_lec_svg(summary: SimulationSummary, width: int = 620, height: int = 260) -> str:
    """Render a standalone inline SVG Loss Exceedance Curve (LEC) with risk tolerance marker."""
    pts = summary.exceedance_curve
    if not pts:
        return "<svg></svg>"

    pad_l, pad_r, pad_t, pad_b = 62, 24, 24, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    # Cap X axis at max(P99, risk_tolerance * 1.15) so curve detail is readable
    max_x = max(summary.var_99, summary.risk_tolerance_usd * 1.15, 1.0)

    def sx(loss_val: float) -> float:
        return pad_l + min(loss_val / max_x, 1.0) * plot_w

    def sy(prob: float) -> float:
        return pad_t + (1.0 - min(max(prob, 0.0), 1.0)) * plot_h

    coords = [(sx(p["loss_usd"]), sy(p["exceedance_prob"])) for p in pts if p["loss_usd"] <= max_x * 1.02]
    if not coords:
        coords = [(pad_l, pad_t + plot_h)]

    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    area_poly = f"{coords[0][0]:.1f},{pad_t + plot_h:.1f} {polyline} {coords[-1][0]:.1f},{pad_t + plot_h:.1f}"

    # Horizontal gridlines at 0%, 25%, 50%, 75%, 100%
    grid_lines = []
    for pct in (0, 25, 50, 75, 100):
        gy = sy(pct / 100.0)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" stroke="#334155" stroke-dasharray="3,3" />'
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{pct}%</text>'
        )

    # X axis ticks
    x_ticks = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = max_x * frac
        gx = sx(val)
        x_ticks.append(
            f'<text x="{gx:.1f}" y="{pad_t + plot_h + 18}" fill="#94a3b8" font-size="11" text-anchor="middle">{html.escape(fmt_usd(val))}</text>'
        )

    # Risk tolerance vertical line
    tol_x = sx(summary.risk_tolerance_usd)
    tol_marker = (
        f'<line x1="{tol_x:.1f}" y1="{pad_t}" x2="{tol_x:.1f}" y2="{pad_t + plot_h}" stroke="#f97316" stroke-width="2" stroke-dasharray="5,4" />'
        f'<text x="{min(tol_x + 5, width - 110):.1f}" y="{pad_t + 14}" fill="#fdba74" font-size="11" font-weight="600">'
        f'Tolerance {html.escape(fmt_usd(summary.risk_tolerance_usd))} ({summary.prob_exceed_tolerance * 100:.1f}%)</text>'
    )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Loss Exceedance Curve">'
        f'<rect width="{width}" height="{height}" rx="8" fill="#0b1220" />'
        f'{"".join(grid_lines)}'
        f'<polygon points="{area_poly}" fill="#38bdf8" fill-opacity="0.16" />'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{polyline}" />'
        f'{tol_marker}'
        f'{"".join(x_ticks)}'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" fill="#cbd5e1" font-size="11" text-anchor="middle">Annualized Financial Loss (USD)</text>'
        f'</svg>'
    )


def render_histogram_svg(summary: SimulationSummary, width: int = 620, height: int = 240) -> str:
    """Render a standalone inline SVG histogram of simulated annualized losses."""
    bins = summary.histogram_bins
    if not bins:
        return "<svg></svg>"

    pad_l, pad_r, pad_t, pad_b = 52, 20, 20, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_pct = max((b["pct"] for b in bins), default=1.0) or 1.0
    bar_w = plot_w / len(bins)

    bars = []
    for i, b in enumerate(bins):
        bh = (b["pct"] / max_pct) * plot_h
        bx = pad_l + i * bar_w
        by = pad_t + plot_h - bh
        bars.append(
            f'<rect x="{bx + 1:.1f}" y="{by:.1f}" width="{max(bar_w - 2, 1):.1f}" height="{bh:.1f}" rx="2" fill="#818cf8" fill-opacity="0.85">'
            f'<title>{html.escape(fmt_usd(b["bin_start"]))} - {html.escape(fmt_usd(b["bin_end"]))}: {b["pct"]:.1f}%</title></rect>'
        )

    max_x = bins[-1]["bin_end"]
    ticks = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = pad_l + frac * plot_w
        ticks.append(
            f'<text x="{tx:.1f}" y="{pad_t + plot_h + 18}" fill="#94a3b8" font-size="11" text-anchor="middle">{html.escape(fmt_usd(max_x * frac))}</text>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Annualized Loss Histogram">'
        f'<rect width="{width}" height="{height}" rx="8" fill="#0b1220" />'
        f'{"".join(bars)}'
        f'{"".join(ticks)}'
        f'<text x="{pad_l - 8}" y="{pad_t + 10}" fill="#94a3b8" font-size="10" text-anchor="end">{max_pct:.0f}%</text>'
        f'<text x="{pad_l - 8}" y="{pad_t + plot_h}" fill="#94a3b8" font-size="10" text-anchor="end">0%</text>'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" fill="#cbd5e1" font-size="11" text-anchor="middle">Simulated Annual Loss Distribution (capped at P98)</text>'
        f'</svg>'
    )


def render_executive_html(
    summaries: list[SimulationSummary],
    *,
    rosi_results: list[ControlRosiAnalysis] | None = None,
    calibration_meta: dict[str, Any] | None = None,
) -> str:
    """Render a standalone, board-ready HTML executive risk quantification report."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    total_eal = sum(s.expected_annual_loss for s in summaries)
    max_var95 = max((s.var_95 for s in summaries), default=0.0)
    max_exceed = max((s.prob_exceed_tolerance for s in summaries), default=0.0)

    summary_rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(s.scenario_id)}</code></td>"
        f"<td><strong>{html.escape(s.scenario_name)}</strong></td>"
        f"<td class='num'>{s.mean_lef:.2f}/yr</td>"
        f"<td class='num'><strong>{html.escape(fmt_usd(s.expected_annual_loss))}</strong></td>"
        f"<td class='num'>{html.escape(fmt_usd(s.median_annual_loss))}</td>"
        f"<td class='num'>{html.escape(fmt_usd(s.var_90))}</td>"
        f"<td class='num'><strong>{html.escape(fmt_usd(s.var_95))}</strong></td>"
        f"<td class='num'>{html.escape(fmt_usd(s.cvar_95))}</td>"
        f"<td class='num'>{s.prob_exceed_tolerance * 100:.1f}%</td>"
        "</tr>"
        for s in summaries
    )

    scenario_cards = []
    for s in summaries:
        scenario_cards.append(
            "<section class='scenario-card'>"
            f"<h3>{html.escape(s.scenario_name)} <code>{html.escape(s.scenario_id)}</code></h3>"
            f"<p class='meta'>Iterations: <strong>{s.iterations:,}</strong> · Mean LEF: <strong>{s.mean_lef:.2f} events/yr</strong> · "
            f"Primary EAL: <strong>{html.escape(fmt_usd(s.mean_primary_loss_annual))}</strong> · "
            f"Secondary EAL: <strong>{html.escape(fmt_usd(s.mean_secondary_loss_annual))}</strong> · "
            f"CPI Factor: <strong>{s.inflation_factor:.3f}x</strong></p>"
            "<div class='charts-grid'>"
            f"<div><h4>Loss Exceedance Curve (LEC)</h4>{render_lec_svg(s)}</div>"
            f"<div><h4>Annualized Loss Distribution</h4>{render_histogram_svg(s)}</div>"
            "</div></section>"
        )

    rosi_section = ""
    if rosi_results:
        rosi_rows = "".join(
            "<tr>"
            f"<td><strong>{html.escape(r.control_name)}</strong></td>"
            f"<td class='num'>{html.escape(fmt_usd(r.annual_control_cost_usd))}</td>"
            f"<td class='num'>{html.escape(fmt_usd(r.baseline_eal))}</td>"
            f"<td class='num'>{html.escape(fmt_usd(r.mitigated_eal))}</td>"
            f"<td class='num'>{html.escape(fmt_usd(r.annual_risk_reduction_usd))}</td>"
            f"<td class='num'><strong>{r.rosi_pct:+.1f}%</strong></td>"
            "</tr>"
            for r in rosi_results
        )
        rosi_section = (
            "<h2>Control Investment ROSI (Return on Security Investment)</h2>"
            "<table><thead><tr><th>Proposed Control</th><th class='num'>Annual Cost</th>"
            "<th class='num'>Baseline EAL</th><th class='num'>Mitigated EAL</th>"
            "<th class='num'>Risk Reduction</th><th class='num'>ROSI</th></tr></thead>"
            f"<tbody>{rosi_rows}</tbody></table>"
        )

    cal_note = ""
    if calibration_meta and calibration_meta.get("fred_cpi"):
        fc = calibration_meta["fred_cpi"]
        cal_note = (
            f" · FRED CPIAUCSL Inflation Adjustment: {fc.get('inflation_factor')}x "
            f"({fc.get('base_year')} → {fc.get('latest_date')})"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FAIR Monte Carlo Cyber Risk Quantification Report</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f1f5f9; --border:#334155; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 2rem; line-height: 1.5; }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  .subtitle {{ color: var(--muted); margin-bottom: 1.5rem; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.25rem; }}
  .kpi .label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.75rem; font-weight: 700; margin-top: 0.25rem; color: #38bdf8; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border-radius: 10px; overflow: hidden; margin-bottom: 2rem; }}
  th, td {{ padding: 0.7rem 0.85rem; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #0b1220; color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  td.num, th.num {{ text-align: right; }}
  code {{ background: #0b1220; padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.85em; }}
  .scenario-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem; margin-bottom: 1.5rem; }}
  .scenario-card h3 {{ margin: 0 0 0.35rem 0; }}
  .scenario-card h4 {{ margin: 0.5rem 0; color: #cbd5e1; font-size: 0.9rem; }}
  .meta {{ color: var(--muted); font-size: 0.9rem; margin-top: 0; }}
  .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 1rem; }}
</style>
</head>
<body>
<div class="container">
  <h1>FAIR Monte Carlo Cyber Risk Quantification Executive Report</h1>
  <p class="subtitle">Generated UTC: <code>{html.escape(generated_at)}</code>{html.escape(cal_note)}</p>

  <div class="kpis">
    <div class="kpi"><div class="label">Scenarios Quantified</div><div class="val">{len(summaries)}</div></div>
    <div class="kpi"><div class="label">Aggregate Expected Annual Loss</div><div class="val">{html.escape(fmt_usd(total_eal))}</div></div>
    <div class="kpi"><div class="label">Peak Single-Scenario 95% VaR</div><div class="val">{html.escape(fmt_usd(max_var95))}</div></div>
    <div class="kpi"><div class="label">Max Prob. Exceeding Tolerance</div><div class="val">{max_exceed * 100:.1f}%</div></div>
  </div>

  <h2>Portfolio Risk Exposure Summary</h2>
  <table>
    <thead>
      <tr>
        <th>ID</th><th>Scenario</th><th class="num">Mean LEF</th>
        <th class="num">Expected Annual Loss</th><th class="num">Median (P50)</th>
        <th class="num">90% VaR</th><th class="num">95% VaR</th>
        <th class="num">Tail CVaR 95%</th><th class="num">P(&gt; Tolerance)</th>
      </tr>
    </thead>
    <tbody>{summary_rows}</tbody>
  </table>

  {rosi_section}

  <h2>Scenario Probability Curves</h2>
  {"".join(scenario_cards)}
</div>
</body>
</html>
"""


def write_executive_reports(
    summaries: list[SimulationSummary],
    output_dir: str | Path,
    *,
    rosi_results: list[ControlRosiAnalysis] | None = None,
    calibration_meta: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write executive HTML, Markdown, and JSON reports to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    html_path = out / "risk_quantification_report.html"
    md_path = out / "risk_quantification_report.md"
    json_path = out / "risk_quantification_report.json"

    html_path.write_text(
        render_executive_html(
            summaries, rosi_results=rosi_results, calibration_meta=calibration_meta
        ),
        encoding="utf-8",
    )

    lines = [
        "# FAIR Monte Carlo Cyber Risk Quantification Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Scenarios Modeled:** `{len(summaries)}`",
        f"- **Aggregate Expected Annual Loss (EAL):** **{fmt_usd(sum(s.expected_annual_loss for s in summaries))}**",
        "",
        "| ID | Scenario | Mean LEF | Expected Annual Loss | Median (P50) | 90% VaR | 95% VaR | Tail CVaR 95% | P(> Tolerance) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.scenario_id}` | {s.scenario_name} | {s.mean_lef:.2f}/yr | "
            f"**{fmt_usd(s.expected_annual_loss)}** | {fmt_usd(s.median_annual_loss)} | "
            f"{fmt_usd(s.var_90)} | **{fmt_usd(s.var_95)}** | {fmt_usd(s.cvar_95)} | "
            f"{s.prob_exceed_tolerance * 100:.1f}% |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calibration": calibration_meta or {},
        "scenarios": [s.to_report_dict() for s in summaries],
        "rosi": [r.to_dict() for r in (rosi_results or [])],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"html": html_path, "markdown": md_path, "json": json_path}
