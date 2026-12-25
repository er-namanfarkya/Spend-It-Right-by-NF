"""
End-to-end runner:
  1. Loads data/INvideos.csv if present (or clearly labeled SIMULATED_DEV dataset)
  2. Builds strictly causal pre-post features & anonymizes all creator IDs
  3. Trains Trend Scout, Influencer Intel (Conformal GBRT), and Campaign Auditor
  4. Runs all 4 mandatory evaluation checks & generates charts
  5. Exports artifacts/bundle.json (used by FastAPI backend & standalone HTML prototype)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running via `python3 src/run_all.py` from project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.campaign_auditor import CampaignAuditor
from src.agents.influencer_intel import ConformalGBRT
from src.agents.orchestrator import build_candidates, parse_goal_text, solve_campaign_plan
from src.agents.trend_scout import TrendScout
from src.data_pipeline import build_zero_leakage_features, load_posts, temporal_split
from src.evaluate import run_four_checks


def main() -> None:
    data_dir = ROOT / "data"
    art_dir = ROOT / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading creator posts dataset...")
    raw_df, data_source = load_posts(data_dir)
    feat_df = build_zero_leakage_features(raw_df)
    train_df, cal_df, test_df = temporal_split(feat_df, train_frac=0.70, cal_frac=0.12)
    print(f"      data_source={data_source} | creators={raw_df['creator_id'].nunique()} | rows={len(feat_df)} (train={len(train_df)}, cal={len(cal_df)}, test={len(test_df)})")

    print("[2/5] Fitting Trend Scout, Influencer Intel (Conformal GBRT), and Campaign Auditor...")
    trend_scout = TrendScout().fit(train_df)
    intel_model = ConformalGBRT(n_estimators=85, learning_rate=0.08, max_depth=3, min_samples_leaf=12, alpha=0.20)
    intel_model.fit(train_df, cal_df)
    auditor = CampaignAuditor().fit(train_df)
    intel_model.save(art_dir / "influencer_intel_model.json")

    print("[3/5] Running 4 mandatory evaluation checks & generating charts...")
    metrics = run_four_checks(
        train_df=train_df,
        cal_df=cal_df,
        test_df=test_df,
        model=intel_model,
        trend_scout=trend_scout,
        auditor=auditor,
        artifacts_dir=art_dir,
        backtest_budget=1_000_000,
    )
    metrics["data_source"] = data_source
    metrics["total_creators"] = int(raw_df["creator_id"].nunique())
    metrics["total_raw_posts"] = int(len(raw_df))

    print("[4/5] Building default candidate pool & example ₹10L sunscreen plan...")
    default_goal = "We are launching a sunscreen for college students and we have ₹10 lakh"
    parsed = parse_goal_text(default_goal)
    candidates = build_candidates(
        hist_df=feat_df,
        trend_scout=trend_scout,
        intel_model=intel_model,
        auditor=auditor,
        inferred_topics=parsed["inferred_topics"],
        risk_profile=parsed["risk_profile"],
    )
    default_plan = solve_campaign_plan(candidates, budget_inr=parsed["budget_inr"], min_creators=3)

    bundle = {
        "data_source": data_source,
        "generated_note": (
            "Real public YouTube India Trending data (anonymized creator IDs)"
            if data_source == "REAL_PUBLIC"
            else "SIMULATED_DEV fallback dataset — drop real data/INvideos.csv into data/ and re-run python3 src/run_all.py"
        ),
        "default_goal": default_goal,
        "parsed_default_goal": parsed,
        "trend_forecasts": [t.to_dict() for t in trend_scout.all_sorted()],
        "candidates": [c.to_dict() for c in candidates],
        "default_plan": default_plan,
        "metrics": metrics,
    }
    (art_dir / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    (art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("[5/5] Summary:")
    b = metrics["baselines"]
    c = metrics["calibration"]
    bt = metrics["backtest"]
    print(f"      MAE log-views -> GBRT: {b['trained_gbrt']['mae_log']:.4f} | Recent-3 Avg: {b['recent_3post_avg']['mae_log']:.4f} | LLM-Proxy: {b['llm_heuristic_proxy']['mae_log']:.4f}")
    print(f"      80% Calibration -> Actual coverage: {c['empirical_coverage_pct']:.1f}% (below p10: {c['below_p10_pct']:.1f}%, above p90: {c['above_p90_pct']:.1f}%)")
    print(f"      ₹10L Backtest -> Our Plan: {bt['our_plan_realized_views']:,} vs Most-Followed: {bt['most_followed_realized_views']:,} ({bt['realized_lift_pct']:+.1f}% lift)")
    print(f"      Saved bundle to {art_dir / 'bundle.json'}")


if __name__ == "__main__":
    main()
