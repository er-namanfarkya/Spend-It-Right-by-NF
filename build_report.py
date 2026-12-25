"""
Generates the 5-page PDF report (EnCode 2027 · Live2.ai Deliverable #3)
directly from artifacts/metrics.json, artifacts/bundle.json, and matplotlib charts.
Never hardcodes model metrics — everything is read dynamically from the pipeline outputs.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from weasyprint import HTML

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
REPORT_OUT = ROOT / "report" / "Spend_It_Right_Report.pdf"
DELIVERABLE_PDF = ROOT.parent / "artifacts" / "file_generation" / "ttl=63d" / "output" / "Spend_It_Right_Report.pdf"


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    bundle = json.loads((ART / "bundle.json").read_text(encoding="utf-8"))
    m = bundle["metrics"]
    b = m["baselines"]
    c = m["calibration"]
    bt = m["backtest"]
    dp = bundle["default_plan"]

    img_base = _img_b64(ART / "baseline_comparison.png")
    img_cal = _img_b64(ART / "calibration.png")
    img_bt = _img_b64(ART / "backtest_budget.png")

    top_alloc_rows = "".join(
        f"<tr>"
        f"<td><strong>{a['creator_id']}</strong></td>"
        f"<td>{a['primary_topic'].replace('_', ' ').title()}</td>"
        f"<td>{a['allocated_posts']}</td>"
        f"<td>₹{a['allocated_spend_inr']:,}</td>"
        f"<td>{a['expected_views_p50']:,} <span class='muted'>({a['expected_views_p10']:,}–{a['expected_views_p90']:,})</span></td>"
        f"<td>{a['trend_status']} / {a['audit_status']}</td>"
        f"</tr>"
        for a in dp["allocations"][:8]
    )

    data_banner = (
        "REAL PUBLIC DATA — YouTube India Trending (INvideos.csv, anonymized)"
        if bundle["data_source"] == "REAL_PUBLIC"
        else "SIMULATED_DEV BASELINE — Replace with real data/INvideos.csv and re-run src/run_all.py before final submission"
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; color: #0F172A; font-size: 9.5pt; line-height: 1.45; }}
  .cover {{ background: #1E1B4B; color: #FFFFFF; padding: 18px 22px; border-radius: 10px; margin-bottom: 14px; }}
  .cover h1 {{ margin: 0 0 4px; font-size: 20pt; letter-spacing: -0.02em; }}
  .cover .sub {{ color: #C7D2FE; font-size: 10.5pt; margin: 0; }}
  .badge {{ display: inline-block; margin-top: 8px; padding: 3px 9px; border-radius: 99px; font-size: 7.5pt; font-weight: 700; background: #FEF3C7; color: #92400E; }}
  h2 {{ font-size: 12.5pt; color: #312E81; border-bottom: 1.5px solid #E2E8F0; padding-bottom: 3px; margin: 14px 0 7px; }}
  h3 {{ font-size: 10pt; color: #0F172A; margin: 10px 0 4px; }}
  p {{ margin: 4px 0 7px; color: #334155; }}
  .kpi-row {{ display: table; width: 100%; border-collapse: separate; border-spacing: 8px 0; margin: 8px -8px 12px; }}
  .kpi-box {{ display: table-cell; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 9px 11px; text-align: left; }}
  .kpi-lbl {{ font-size: 7.5pt; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-num {{ font-size: 13.5pt; font-weight: 700; color: #0F172A; }}
  table.dt {{ width: 100%; border-collapse: collapse; margin: 6px 0 10px; font-size: 8.3pt; }}
  table.dt th, table.dt td {{ border-bottom: 1px solid #E2E8F0; padding: 5px 6px; text-align: left; }}
  table.dt th {{ background: #F1F5F9; color: #334155; font-weight: 700; }}
  .muted {{ color: #64748B; font-size: 7.6pt; }}
  .chart {{ width: 100%; max-height: 205px; object-fit: contain; border: 1px solid #E2E8F0; border-radius: 6px; margin: 6px 0 10px; }}
  .callout {{ background: #EEF2FF; border-left: 3px solid #4F46E5; padding: 8px 11px; border-radius: 4px; margin: 7px 0; font-size: 8.8pt; color: #1E1B4B; }}
  .page-break {{ page-break-before: always; }}
  ul {{ margin: 4px 0 8px 16px; padding: 0; color: #334155; }}
  li {{ margin-bottom: 3px; }}
</style>
</head>
<body>
  <div class="cover">
    <h1>Spend It Right</h1>
    <p class="sub">An AI-Native Co-Pilot for Creator Campaign Planning · Live2.ai × EnCode 2027 (IIT Guwahati)</p>
    <span class="badge">{data_banner}</span>
  </div>

  <h2>1. Executive Summary &amp; Core Architecture</h2>
  <p>
    Brand managers today pick creators by filtering spreadsheets and guessing before spending real budget.
    <strong>Spend It Right</strong> flips that workflow: a manager enters a goal and budget in one sentence
    (e.g., <em>"We are launching a sunscreen for college students and we have ₹10 lakh"</em>), and three specialist
    agents collaborate behind a <strong>single unified decision interface</strong> — with zero forms, zero hallucinated numbers,
    and live re-optimization when the manager pushes back.
  </p>

  <div class="kpi-row">
    <div class="kpi-box"><div class="kpi-lbl">Model MAE (log views)</div><div class="kpi-num">{b['trained_gbrt']['mae_log']:.4f}</div></div>
    <div class="kpi-box"><div class="kpi-lbl">80% CI Coverage</div><div class="kpi-num">{c['empirical_coverage_pct']:.1f}%</div></div>
    <div class="kpi-box"><div class="kpi-lbl">Backtest Lift vs Naive</div><div class="kpi-num">{bt['realized_lift_pct']:+.1f}%</div></div>
    <div class="kpi-box"><div class="kpi-lbl">Default ₹10L Plan</div><div class="kpi-num">{dp['total_creators_selected']} Creators</div></div>
  </div>

  <table class="dt">
    <thead><tr><th>Agent</th><th>Responsibility</th><th>Method / Model</th></tr></thead>
    <tbody>
      <tr><td><strong>Trend Scout</strong></td><td>Which topics are likely to grow in coming weeks</td><td>Weekly median-view time-series regression (<code>scipy.stats.linregress</code>)</td></tr>
      <tr><td><strong>Influencer Intel</strong></td><td>Predict next-post performance vs. creator's usual + 80% CI</td><td><strong>Residual GBRT</strong> (pure NumPy) over trailing 3-post avg + <strong>Split Conformal Prediction</strong></td></tr>
      <tr><td><strong>Campaign Auditor</strong></td><td>Check metric reliability &amp; brand-safety fit</td><td>View-spike vs. comment-ratio checks, robust MAD stats, keyword risk screening</td></tr>
      <tr><td><strong>Orchestrator</strong></td><td>Resolve disagreements &amp; allocate exact ₹ budget</td><td><strong>Google OR-Tools</strong> Integer Programming (SCIP/CBC) with confidence haircuts &amp; post caps</td></tr>
    </tbody>
  </table>

  <div class="callout">
    <strong>Disagreement Resolution Rule:</strong> When <em>Trend Scout</em> sees a surging topic and <em>Influencer Intel</em> predicts
    strong upside, but <em>Campaign Auditor</em> marks a creator <code>REVIEW_SUGGESTED</code>, the system does <strong>not</strong> hide
    the conflict or accuse anyone of fraud. It surfaces the disagreement explicitly, applies a 38% confidence haircut, and caps
    allocation at <strong>1 pilot post</strong> so the manager can decide with eyes open.
  </div>

  <h2>2. Data Provenance, Privacy &amp; Zero-Leakage Design</h2>
  <ul>
    <li><strong>Dataset Schema:</strong> Designed for the public <strong>YouTube India Trending dataset</strong> (<code>data/INvideos.csv</code>). Current report run status: <strong>{m['data_source']}</strong> ({m['total_creators']} creators, {m['total_raw_posts']} raw posts; {m['split']['train_rows']} train / {m['split']['cal_rows']} calibration / {m['split']['test_rows']} held-out future test rows).</li>
    <li><strong>Anonymization:</strong> Raw channel titles are stripped immediately at ingestion and replaced with deterministic IDs (<code>Creator_001</code>, <code>Creator_002</code>, …). No creator is contacted and no names appear in any output.</li>
    <li><strong>Causal Feature Engineering:</strong> All creator rolling means, standard deviations, engagement rates, and topic momentum use <code>shift(1)</code> strictly prior posts only. <code>follower_count_snapshot</code> is excluded from ML features and used <em>only</em> for the naive baseline comparison.</li>
    <li><strong>Simulated Values Labeled:</strong> Because public datasets lack private sponsorship contracts, per-post fees in INR are simulated via a realistic CPM band (₹240–₹480 per 1K median views) and explicitly marked <code>SIMULATED</code> throughout the UI and report.</li>
  </ul>

  <div class="page-break"></div>

  <h2>3. Check 1 &amp; 2 — Temporal Split &amp; Baseline Comparison</h2>
  <p>
    Training uses older posts up to <strong>{m['split']['train_end']}</strong>; evaluation runs strictly on held-out later posts
    (<strong>{m['split']['test_start']} → {m['split']['test_end']}</strong>). We benchmark our Residual GBRT against two baselines:
    (1) each creator's own recent 3-post average, and (2) an LLM-style heuristic proxy guessing from static history and format cues.
  </p>
  <img class="chart" src="data:image/png;base64,{img_base}" />
  <table class="dt">
    <thead><tr><th>Model / Baseline</th><th>MAE (log1p views)</th><th>RMSE (log1p views)</th><th>MAPE (%)</th></tr></thead>
    <tbody>
      <tr><td><strong>Trained Residual GBRT (Influencer Intel)</strong></td><td><strong>{b['trained_gbrt']['mae_log']:.4f}</strong></td><td><strong>{b['trained_gbrt']['rmse_log']:.4f}</strong></td><td><strong>{b['trained_gbrt']['mape_pct']:.1f}%</strong></td></tr>
      <tr><td>Recent 3-Post Average Baseline</td><td>{b['recent_3post_avg']['mae_log']:.4f}</td><td>{b['recent_3post_avg']['rmse_log']:.4f}</td><td>{b['recent_3post_avg']['mape_pct']:.1f}%</td></tr>
      <tr><td>LLM-Style Heuristic Proxy</td><td>{b['llm_heuristic_proxy']['mae_log']:.4f}</td><td>{b['llm_heuristic_proxy']['rmse_log']:.4f}</td><td>{b['llm_heuristic_proxy']['mape_pct']:.1f}%</td></tr>
    </tbody>
  </table>

  <h2>4. Check 3 — 80% Conformal Confidence Calibration</h2>
  <p>
    Using heteroscedastic <strong>Split Conformal Prediction</strong> scaled by each creator's trailing log-view volatility
    (<code>q̂ = {c['conformal_q_hat']:.3f}</code>), the model outputs calibrated <code>[p10, p50, p90]</code> ranges.
    On held-out future posts, <strong>{c['empirical_coverage_pct']:.1f}%</strong> of actual results fell inside the 80% prediction band
    ({c['below_p10_pct']:.1f}% below p10, {c['above_p90_pct']:.1f}% above p90).
  </p>
  <img class="chart" src="data:image/png;base64,{img_cal}" />

  <div class="page-break"></div>

  <h2>5. Check 4 — Simulated ₹10,00,000 Budget Backtest</h2>
  <p>
    Holding budget constant at <strong>₹{bt['budget_inr']:,}</strong> with identical simulated creator prices, we compare
    realized views in the held-out future window for our 3-agent OR-Tools plan versus a naive strategy that buys the
    most-followed creators.
  </p>
  <img class="chart" src="data:image/png;base64,{img_bt}" />
  <table class="dt">
    <thead><tr><th>Strategy</th><th>Spend (Simulated)</th><th>Creators Picked</th><th>Realized Future Views</th></tr></thead>
    <tbody>
      <tr><td><strong>Spend It Right (3 Agents + OR-Tools)</strong></td><td>₹{bt['our_plan_spend_inr']:,}</td><td>{bt['our_plan_creators']}</td><td><strong>{bt['our_plan_realized_views']:,} ({bt['realized_lift_pct']:+.1f}%)</strong></td></tr>
      <tr><td>Naive Baseline (Most-Followed Creators)</td><td>₹{bt['most_followed_spend_inr']:,}</td><td>{bt['most_followed_creators']}</td><td>{bt['most_followed_realized_views']:,}</td></tr>
    </tbody>
  </table>

  <h3>Example Recommended Allocation (₹10L Sunscreen Launch)</h3>
  <table class="dt">
    <thead><tr><th>Creator</th><th>Topic</th><th>Posts</th><th>Spend (Sim)</th><th>Predicted Views (80% CI)</th><th>Trend / Audit</th></tr></thead>
    <tbody>{top_alloc_rows}</tbody>
  </table>

  <h2>6. Honest Limitations &amp; Reproduction Steps</h2>
  <ul>
    <li><strong>Simulated Prices:</strong> Negotiation quotes vary in reality; actual creator rate cards should replace CPM simulations before spending real funds.</li>
    <li><strong>Trend Reversal Risk:</strong> Linear weekly momentum can lag sudden meme/algorithm shifts between planning and publishing.</li>
    <li><strong>Snapshot Proxies:</strong> Public trending datasets do not always preserve historical follower counts at publish time; this is excluded from ML training and flagged explicitly.</li>
    <li><strong>Anomaly Ethics:</strong> <code>REVIEW_SUGGESTED</code> flags indicate unusual patterns worth checking manually — never accusations of fraud.</li>
  </ul>
  <div class="callout">
    <strong>Reproduce in 2 commands:</strong><br/>
    1. Place Kaggle <code>INvideos.csv</code> inside <code>data/INvideos.csv</code> (optional; falls back to <code>SIMULATED_DEV</code>).<br/>
    2. Run <code>python3 src/run_all.py &amp;&amp; python3 src/build_web_app.py &amp;&amp; python3 src/build_report.py</code>
  </div>
</body>
</html>
"""

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DELIVERABLE_PDF.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=html).write_pdf(str(REPORT_OUT))
    HTML(string=html).write_pdf(str(DELIVERABLE_PDF))
    print(f"Generated PDF report: {REPORT_OUT}")
    print(f"Copied PDF deliverable: {DELIVERABLE_PDF}")


if __name__ == "__main__":
    main()
