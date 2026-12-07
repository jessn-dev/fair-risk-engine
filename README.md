# Monte Carlo Risk Quantification Engine (FAIR Model)

**Empirical Cyber Risk Quantification (CRQ) & Executive Decision Engine** — simulating annualized financial loss exposure for technical security scenarios (database breach, ransomware downtime, cloud API takeover, insider exfiltration) using the **Factor Analysis of Information Risk (FAIR)** taxonomy, empirical incident datasets, and live public threat/economic APIs.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](run_simulation.py)
[![Continuous FAIR Calibration](https://github.com/jessn-dev/fair-risk-engine/actions/workflows/fair-risk-pages.yml/badge.svg)](https://github.com/jessn-dev/fair-risk-engine/actions/workflows/fair-risk-pages.yml)
[![Streamlit on GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages%20(Stlite)-FF4B4B?logo=streamlit&logoColor=white)](https://jessn-dev.github.io/fair-risk-engine/)
[![Static Executive Report](https://img.shields.io/badge/Executive%20Report-SVG%20HTML%20Dashboard-0EA5E9)](https://jessn-dev.github.io/fair-risk-engine/report.html)

> **Live Demo:** Launch the interactive FAIR Monte Carlo Streamlit dashboard directly in your browser at **[jessn-dev.github.io/fair-risk-engine](https://jessn-dev.github.io/fair-risk-engine/)** (serverless Stlite / WebAssembly refreshed automatically via GitHub Actions), or view the instant static executive report with inline SVG Loss Exceedance Curves at **[jessn-dev.github.io/fair-risk-engine/report.html](https://jessn-dev.github.io/fair-risk-engine/report.html)**.

---

## 1. Business Problem & GRC Alignment

### The Problem
Most risk registers rely on qualitative Red / Yellow / Green heatmaps ("High Impact × Medium Likelihood") that cannot answer the two questions Boards and CFOs actually ask:
1. *"What is our probable financial loss exposure in dollars over the next 12 months—and what is our 1-in-20 year worst-case tail risk?"*
2. *"If we spend $250K on a new security control, how much expected annual risk does it actually retire (ROSI)?"*

This engine replaces subjective color ratings with a **10,000-iteration FAIR Monte Carlo simulation** grounded in real historical breach records and live threat/economic telemetry.

### Framework Mapping

| Engine Capability | NIST CSF 2.0 | Open FAIR / ISO 27005 | SEC / Board Governance |
| :--- | :--- | :--- | :--- |
| **Empirical prior calibration (`calibrate_priors.py`)** | `ID.RA-01`, `ID.RA-04` | Loss Magnitude & Frequency Calibration | Auditable, reproducible quantitative methodology |
| **Live EPSS vulnerability susceptibility modeling** | `ID.RA-01`, `ID.RA-05` | Vulnerability / Susceptibility (`TEF × Vuln = LEF`) | Real-time threat-informed exposure tracking |
| **Loss Exceedance Curves (LEC), VaR & CVaR** | `GV.RM-01`, `GV.RM-02` | Annualized Loss Exposure (ALE) & Tail Risk | Risk appetite thresholds & cyber insurance sizing |
| **Control Investment ROSI ("What-If") simulator** | `GV.RM-03`, `ID.RA-06` | Risk Treatment Cost-Benefit Analysis | Capital allocation & SEC Form 8-K Item 1.05 materiality |

---

## 2. Data Calibration & Empirical Grounding

Unlike toy calculators that hardcode arbitrary Min/Most Likely/Max guesses, [calibrate_priors.py](calibrate_priors.py) ingests real open-source datasets and live public APIs to derive empirical distributions:

| Source | Type | How It Calibrates the FAIR Engine |
| :--- | :--- | :--- |
| **VERIS Community Database (VCDB)** (`vz-risk/VCDB`) | Open-source JSON corpus (10,000+ incidents) | Extracts empirical compromised record counts, NAICS industries, and attack vectors (`--vcdb-dir` or `--fetch-vcdb-github`). |
| **HHS OCR "Wall of Shame" Breach Portal** | Public CSV (500+ individual breaches) | Directly parses official HHS OCR CSV exports (`--hhs-csv`) and bundled empirical distributions to calibrate Healthcare record counts and Secondary Loss exposure. |
| **State AG Breach Disclosures (CA / TX)** | Public breach notifications | Calibrates retail/regional notification and regulatory Secondary Loss parameters. |
| **Cyentia IRIS Public Benchmarks** | Published Lognormal $(\mu, \sigma)$ parameters | Models heavy-tailed financial losses accurately across revenue bands (`data/cyentia_iris_benchmarks.json`). |
| **FIRST.org EPSS API** (`api.first.org/data/v1/epss`) | Live public API (no key required) | Queries empirical 30-day exploitation probability for real CVEs in your stack (e.g., `CVE-2023-34362`, `CVE-2021-44228`), annualizes via $1 - (1 - p_{30})^{12}$, and discounts by Defense-in-Depth Control Resistance to dynamically calibrate FAIR Vulnerability. |
| **FRED Economic Data** (`CPIAUCSL`) | Live public CSV (no key required) | Automatically pulls U.S. Consumer Price Index to adjust historical breach costs from base year into current-year dollars. |
| **SEC EDGAR Full-Text Search** (`efts.sec.gov`) | Live public API (no key required) | Pulls real public company **Form 8-K (Item 1.05)** material cybersecurity disclosures as executive Primary Loss reference points. |

---

## 3. FAIR Mathematical Model

For each of $N = 10{,}000$ simulated years:

$$\text{LEF}_i = \text{Poisson}\!\left(\text{TEF}_i \times \text{Vulnerability}_i\right)$$

$$\text{ALE}_i = \sum_{e=1}^{\text{LEF}_i} \Big(\text{Primary Loss}_{i,e} + \mathbb{I}(\text{SLEF}_{i,e}) \times \text{Secondary Loss}_{i,e}\Big) \times \text{CPI}_{\text{FRED}}$$

- **Beta-PERT Distributions** ($\lambda = 4$): Used for Threat Event Frequency (`TEF`), Vulnerability, Secondary Loss Event Frequency (`SLEF`), and bounded loss estimates.
- **Lognormal Distributions** ($\mu, \sigma$): Used for heavy-tailed Primary Losses calibrated via Maximum Likelihood Estimation (MLE) on empirical incident records and Cyentia IRIS benchmarks.
- **Executive Outputs**: Expected Annualized Loss (**EAL**), Median (**P50**), **90% VaR** (1-in-10 yr), **95% VaR** (1-in-20 yr), **99% VaR** (1-in-100 yr), **Conditional VaR 95%** (Expected Shortfall in worst 5% of years), **Loss Exceedance Curve (LEC)**, and **Control Investment ROSI**:

$$\text{ROSI (\%)} = \frac{(\text{Baseline EAL} - \text{Mitigated EAL}) - \text{Annual Control Cost}}{\text{Annual Control Cost}} \times 100$$

---

## 4. Architecture

```mermaid
flowchart LR
    A["Empirical Datasets<br/>(VCDB JSONs, HHS OCR CSV, Cyentia IRIS)"] --> C["calibrate_priors.py<br/>(P10/P50/P90 + Lognormal MLE Fit)"]
    B["Live Public APIs<br/>(FIRST.org EPSS, FRED CPI, SEC EDGAR 8-K)"] --> C
    C --> D["data/calibrated_priors.json<br/>+ data/scenarios.json"]
    D --> E["FAIR Monte Carlo Engine<br/>(src/fair_engine.py, src/distributions.py)"]
    E --> F["Interactive Streamlit Web App<br/>(app.py / Stlite index.html)"]
    E --> G["Jupyter Notebook<br/>(notebooks/fair_monte_carlo_analysis.ipynb)"]
    E --> H["Board-Ready Executive Reports<br/>(HTML with Inline SVG LEC + MD + JSON)"]
```

---

## 5. Quickstart & Local Setup

### 1. Clone & Calibrate Priors from Empirical Data & Live APIs (Zero Dependencies)
```bash
git clone https://github.com/jessn-dev/fair-risk-engine.git
cd fair-risk-engine
python3 calibrate_priors.py
# Optional: merge a downloaded HHS OCR CSV or local vz-risk/VCDB JSON directory:
# python3 calibrate_priors.py --hhs-csv ~/Downloads/breach_report.csv --vcdb-dir ~/VCDB/data/json/validated
```

### 2. Run the Interactive Streamlit Web App
```bash
pip install -r requirements.txt
streamlit run app.py
```
*(Or preview the serverless Stlite WebAssembly version with zero installs: `python3 -m http.server 8000` → open `http://localhost:8000/`)*

### 3. Run the Zero-Dependency CLI & Generate Executive SVG/HTML Reports
```bash
python3 run_simulation.py --iterations 10000 --apply-epss
```
Generates `output/risk_quantification_report.html` (with embedded SVG Loss Exceedance Curves & Histograms), `.md`, and `.json`.

### 4. Explore the Jupyter Notebook
Open [notebooks/fair_monte_carlo_analysis.ipynb](notebooks/fair_monte_carlo_analysis.ipynb) for the complete mathematical walkthrough with pre-executed empirical outputs.

### 5. Run Unit Tests
```bash
python3 -m unittest discover -s tests -v
```

---

## License & Disclaimer

Licensed under the [MIT License](LICENSE).

> **Disclaimer:** This project is intended for educational, portfolio demonstration, and quantitative risk modeling exploration. While it ingests real public threat, economic, and breach datasets (VCDB, HHS OCR, Cyentia IRIS, FIRST.org EPSS, FRED, SEC EDGAR), all modeled scenarios are illustrative and output financial figures do **not** constitute actuarial, legal, insurance underwriting, or formal audit advice.
