# Monte Carlo Risk Quantification Engine (FAIR Model)

**Board-Level Cyber Risk Quantification (CRQ) & Control ROI Engine** — translating technical security scenarios (database breach, ransomware downtime, cloud API takeover, insider exfiltration) into financial loss distributions using the **Factor Analysis of Information Risk (FAIR)** model, empirical breach datasets, and live public threat/economic APIs.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](run_simulation.py)
[![Continuous FAIR Calibration](https://github.com/jessn-dev/fair-risk-engine/actions/workflows/fair-risk-pages.yml/badge.svg)](https://github.com/jessn-dev/fair-risk-engine/actions/workflows/fair-risk-pages.yml)
[![Live Streamlit Dashboard](https://img.shields.io/badge/Live%20Demo-Streamlit%20on%20GitHub%20Pages-FF4B4B?logo=streamlit&logoColor=white)](https://jessn-dev.github.io/fair-risk-engine/)
[![Static Executive Report](https://img.shields.io/badge/Executive%20Report-SVG%20HTML%20Dashboard-0EA5E9)](https://jessn-dev.github.io/fair-risk-engine/report.html)

> **Live App:** Launch the interactive Streamlit dashboard at **[jessn-dev.github.io/fair-risk-engine](https://jessn-dev.github.io/fair-risk-engine/)** (serverless Stlite / WebAssembly refreshed automatically via GitHub Actions; also ready for 1-click deployment on Streamlit Community Cloud via `app.py`) or view the instant static report at **[jessn-dev.github.io/fair-risk-engine/report.html](https://jessn-dev.github.io/fair-risk-engine/report.html)**.

![FAIR Monte Carlo Risk Quantification Engine — Live Interactive Demo](docs/dashboard_demo.gif)

| Loss Exceedance Curve (LEC) & Annualized Loss Distribution | Control ROI Comparator (Inherent vs. Residual Risk) |
| :---: | :---: |
| ![Loss Exceedance Curve & Annualized Loss Histogram](docs/fair_loss_exceedance_curve.png) | ![Control ROI Comparator — Inherent vs Residual Risk](docs/fair_control_roi.png) |

<details>
<summary><strong>📈 View High-Resolution Vector Loss Exceedance Curve (SVG)</strong></summary>

![Loss Exceedance Curve — Inherent Risk vs Residual Risk](docs/loss_exceedance_curve.svg)

</details>

---

## 1. Business Problem & Framework Alignment

### The Problem
Traditional **"Red / Yellow / Green" risk heatmaps** are subjective, ordinal, and fail to answer the CFO's core capital-allocation question: *"How much financial loss are we likely to experience this year—and if we spend $150K on MFA, how many dollars of risk do we actually eliminate?"*

This engine replaces qualitative color boxes with **10,000-trial FAIR Monte Carlo simulations** outputting executive probability curves (**Loss Exceedance Curves**), **10th Percentile (Best Case)**, **Expected Annual Loss (ALE)**, **95th Percentile Value at Risk (Tail Risk)**, and **Inherent vs. Residual Control ROI**.

### Framework Mapping

| Tool Capability | FAIR Ontology | NIST CSF 2.0 | ISO 27005 / 31000 |
| :--- | :--- | :--- | :--- |
| **PERT & Lognormal distribution sampling (10,000+ iterations)** | Loss Event Frequency (LEF) & Loss Magnitude (LM) | `ID.RA-05` (Threats, Vulnerabilities, Likelihoods & Impacts) | Quantitative Risk Analysis |
| **Loss Exceedance Curve (LEC) & 95th Percentile VaR** | Annualized Loss Exposure (ALE) | `GV.RM-02` (Risk Appetite & Tolerance Statements) | Risk Evaluation against Risk Criteria |
| **Before/After Control ROI Simulation (TEF / Vuln / Magnitude)** | Vulnerability / Resistance Strength | `GV.RM-03` (Risk Management in Enterprise Decisions) | Risk Treatment & Cost-Benefit Analysis |

---

## 2. Mathematical Methodology & Empirical Grounding

### Why Beta-PERT & Lognormal (Not a Normal Bell Curve)?
Cybersecurity financial losses are **heavily right-skewed ("fat-tailed")** and bounded below by `$0`: most years have zero or modest losses, while rare catastrophic incidents (mega-breaches, multi-day ERP ransomware) produce losses an order of magnitude above the median. A symmetric normal (Gaussian) bell curve both underestimates tail risk and can generate nonsensical negative losses.

- **Beta-PERT ($\lambda = 4$)**: Converts intuitive three-point Subject-Matter Expert (SME) or empirical percentile estimates (**Minimum / P10**, **Most Likely / P50**, **Maximum / P90**) into a smooth, bounded, right-skewed distribution without over-weighting extreme outliers.
- **Lognormal ($\mu, \sigma$)**: Models heavy-tailed Primary Loss severity calibrated via Maximum Likelihood Estimation (MLE) on historical incident datasets and **Cyentia IRIS** public benchmarks.

### Monte Carlo Simulation Formula
Across **$10{,}000$ simulated years**, each trial computes:

$$\text{Annualized Loss} = \text{Loss Event Frequency (LEF)} \times (\text{Primary Loss} + \text{Secondary Loss})$$

Specifically, per simulated year $i$:
1. Sample Threat Event Frequency $\text{TEF}_i \sim \text{PERT}$ and Vulnerability $\text{Vuln}_i \sim \text{PERT}$ (optionally calibrated live from **FIRST.org EPSS**).
2. Draw annual loss event count $\text{LEF}_i \sim \text{Poisson}(\text{TEF}_i \times \text{Vuln}_i)$.
3. For each event $e = 1 \dots \text{LEF}_i$, sum **Primary Loss** (IR, downtime, recovery) plus conditional **Secondary Loss** (regulatory fines, breach notification, legal exposure triggered with probability $\text{SLEF}$), adjusted to current-year dollars via **FRED CPI (`CPIAUCSL`)**.
4. Aggregate all 10,000 simulated years into **10th Percentile (Best Case)**, **Mean / Expected Annual Loss (ALE)**, **95th Percentile VaR**, **Tail CVaR 95%**, the **Loss Exceedance Curve**, and **Control ROSI**:

$$\text{ROSI} = \frac{(\text{Inherent ALE} - \text{Residual ALE}) - \text{Annual Control Cost}}{\text{Annual Control Cost}} \times 100$$

### Data Calibration & Empirical Lineage (`calibrate_priors.py`)

| Source | Type | How It Grounds the Model |
| :--- | :--- | :--- |
| **VERIS Community Database (VCDB)** (`vz-risk/VCDB`) | Open-source JSON corpus | Extracts empirical record counts, NAICS industries, and attack vectors (`--vcdb-dir` / `--fetch-vcdb-github`). |
| **HHS OCR "Wall of Shame" Breach Portal** | Public CSV (500+ individual breaches) | Parses official HHS CSV exports (`--hhs-csv`) and bundled records to calibrate Healthcare record percentiles & Secondary Loss. |
| **State AG Breach Databases & Cyentia IRIS** | Public breach & lognormal benchmarks | Calibrates retail/regional notification costs and heavy-tailed Lognormal $(\mu, \sigma)$ parameters (`data/cyentia_iris_benchmarks.json`). |
| **FIRST.org EPSS API** (`api.first.org/data/v1/epss`) | Live public API (no key) | Pulls real 30-day exploitation probabilities for stack CVEs to dynamically calibrate FAIR Vulnerability / Susceptibility. |
| **FRED Economic Data** (`CPIAUCSL`) | Live public CSV (no key) | Adjusts historical breach dollar estimates into current-year inflation-adjusted USD. |
| **SEC EDGAR Full-Text Search** (`efts.sec.gov`) | Live public API (no key) | Surfaces real public company **Form 8-K (Item 1.05)** material cybersecurity disclosures as executive Primary Loss benchmarks. |

```mermaid
flowchart LR
    A["Empirical Datasets<br/>(VCDB, HHS OCR CSV, Cyentia IRIS)"] --> C["calibrate_priors.py<br/>(P10/P50/P90 + Lognormal MLE)"]
    B["Live Public APIs<br/>(FIRST.org EPSS, FRED CPI, SEC 8-K)"] --> C
    C --> D["FAIR Monte Carlo Engine<br/>(10,000 Trials: LEF x Primary + Secondary)"]
    D --> E["Interactive Streamlit App<br/>(LEC, KPIs & Inherent vs Residual ROI)"]
    D --> F["Jupyter Notebook &<br/>Static SVG Executive Reports"]
```

---

## 3. Quickstart & Local Setup

### Run the Interactive Streamlit Dashboard Locally
```bash
git clone https://github.com/jessn-dev/fair-risk-engine.git
cd fair-risk-engine
pip install -r requirements.txt
streamlit run app.py
```

### Run Empirical Calibration, CLI Reports & Tests (Zero External Dependencies)
```bash
python3 calibrate_priors.py
python3 run_simulation.py --iterations 10000
python3 -m unittest discover -s tests -v
```

- **Jupyter Notebook:** See [notebooks/fair_monte_carlo_analysis.ipynb](notebooks/fair_monte_carlo_analysis.ipynb) for the pre-executed quantitative walkthrough.
- **Continuous Calibration & Pages:** [`.github/workflows/fair-risk-pages.yml`](.github/workflows/fair-risk-pages.yml) runs unit tests, refreshes live EPSS/FRED/SEC priors weekly and on push, and deploys the interactive Stlite dashboard + static SVG executive report to GitHub Pages.

---

## License & Disclaimer

Licensed under the [MIT License](LICENSE).

> **Disclaimer:** Pre-loaded technical scenarios, industry cost curves, and simulated financial outputs are illustrative benchmarks built for educational and portfolio demonstration purposes. While this engine integrates real public datasets and APIs (VCDB, HHS OCR, Cyentia IRIS, FIRST.org EPSS, FRED, SEC EDGAR), its outputs do **not** constitute actuarial, financial, insurance underwriting, legal, or formal audit advice.
