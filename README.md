# Spend It Right — AI-Native Creator Campaign Co-Pilot
**EnCode 2027 (UDGAM '27, E-Cell IIT Guwahati) × Live2.ai**

An AI-native co-pilot that turns a plain-English campaign goal and budget (e.g., *"We are launching a sunscreen for college students and we have ₹10 lakh"*) into an explained, calibrated, and pushback-ready creator spending plan — powered by **three specialist agents** and a **real trained ML model**.

## Architecture
- **Trend Scout (`src/agents/trend_scout.py`)**: Weekly topic momentum forecasting (`SURGING` / `GROWING` / `STEADY` / `COOLING`).
- **Influencer Intel (`src/agents/influencer_intel.py`)**: Pure-NumPy **Residual Gradient Boosted Regression Trees** over each creator's trailing 3-post average, paired with **Split Conformal Prediction** for calibrated 80% intervals `[p10, p50, p90]`.
- **Campaign Auditor (`src/agents/campaign_auditor.py`)**: Detects unusual engagement/spike patterns and brand-safety risks (`CLEAR` / `REVIEW_SUGGESTED` / `HIGH_VARIANCE` / `OFF_BRAND`). Never accuses — flags items to check.
- **Orchestrator (`src/agents/orchestrator.py`)**: Resolves agent disagreements transparently (e.g. caps `REVIEW_SUGGESTED` creators on surging topics to 1 pilot post with a confidence haircut) and solves exact budget allocation using **Google OR-Tools**.

## Quickstart (Reproduce Everything)
1. **Use Real Public Data (Recommended before submission):**
   - Download `INvideos.csv` (and optional `IN_category_id.json`) from Kaggle's **YouTube Trending Video Dataset**.
   - Place it at `data/INvideos.csv`. All channel names are automatically anonymized to `Creator_001`, `Creator_002`, etc.
   - *(If `data/INvideos.csv` is omitted, the pipeline runs on a clearly-labeled `SIMULATED_DEV` dataset so every script can be verified offline.)*

2. **Install & Run:**
```bash
pip install -r requirements.txt
python3 src/run_all.py
python3 src/build_web_app.py
python3 src/build_report.py
```

3. **Launch Live Server:**
```bash
uvicorn server:app --reload --port 8000
```
Or simply open `web/index.html` directly in any browser!

## Generated Outputs
- `artifacts/bundle.json` — Complete candidate pool, agent outputs, trends, and evaluation metrics.
- `artifacts/influencer_intel_model.json` — Serialized trained Residual GBRT model.
- `artifacts/baseline_comparison.png`, `calibration.png`, `backtest_budget.png` — Evaluation charts.
- `report/Spend_It_Right_Report.pdf` — Report (max 5 pages) generated directly from live metrics.
- `web/index.html` — Interactive AI-native web prototype (works both standalone and with FastAPI).
