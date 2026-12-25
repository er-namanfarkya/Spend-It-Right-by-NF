"""
Mandatory 4-Check Evaluation & Backtest Suite (Page 7 of Live2.ai EnCode 2027 Problem Statement):
  1. Temporal Split Test (train on older posts, test on newer posts; zero leakage audit)
  2. Compare against 2 baselines: (a) Creator's recent 3-post average, (b) LLM-style heuristic guess
  3. 80% Confidence Calibration check (empirical coverage vs. target 80%)
  4. Simulated Budget Backtest (realized views on held-out later posts: Our Plan vs Most-Followed Creators)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.agents.campaign_auditor import CampaignAuditor
from src.agents.influencer_intel import ConformalGBRT, llm_heuristic_baseline_log
from src.agents.orchestrator import build_candidates, solve_campaign_plan
from src.agents.trend_scout import TrendScout


def _mae_log(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _rmse_log(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _mape_views(y_true_views: np.ndarray, y_pred_views: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true_views - y_pred_views) / np.maximum(y_true_views, 1.0)) * 100.0)


def run_four_checks(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model: ConformalGBRT,
    trend_scout: TrendScout,
    auditor: CampaignAuditor,
    artifacts_dir: str | Path = "artifacts",
    backtest_budget: int = 1_000_000,
) -> Dict:
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check 1 & 2: Test on later posts & compare against 2 baselines
    y_true_log = test_df["log_views"].to_numpy(dtype=float)
    y_true_views = test_df["views"].to_numpy(dtype=float)

    p10_views, p50_views, p90_views = model.predict_interval(test_df)
    model_log = model.predict_log(test_df)

    recent_avg_log = test_df["prev_log_views_mean3"].to_numpy(dtype=float)
    recent_avg_views = np.expm1(recent_avg_log)

    llm_proxy_log = llm_heuristic_baseline_log(test_df)
    llm_proxy_views = np.expm1(llm_proxy_log)

    # Check 3: 80% Confidence Calibration
    inside = (y_true_views >= p10_views) & (y_true_views <= p90_views)
    empirical_coverage_pct = float(np.mean(inside) * 100.0)
    below_p10_pct = float(np.mean(y_true_views < p10_views) * 100.0)
    above_p90_pct = float(np.mean(y_true_views > p90_views) * 100.0)
    median_rel_width = float(np.median((p90_views - p10_views) / np.maximum(p50_views, 1.0)))

    # Check 4: Simulated Budget Backtest on held-out later posts
    hist_df = pd.concat([train_df, cal_df], ignore_index=True)
    candidates = build_candidates(
        hist_df=hist_df,
        trend_scout=trend_scout,
        intel_model=model,
        auditor=auditor,
        inferred_topics=["skincare", "college_lifestyle", "fashion_style", "fitness_health", "tech_gadgets"],
        risk_profile="balanced",
    )
    our_plan = solve_campaign_plan(candidates, budget_inr=backtest_budget, min_creators=3)

    # Realized average views per creator in held-out FUTURE test period
    future_realized = test_df.groupby("creator_id")["views"].mean().to_dict()

    def _realized_for_alloc(allocs: List[dict]) -> tuple[int, int]:
        tot_real = 0.0
        covered = 0
        for a in allocs:
            cid = a["creator_id"]
            posts = a["allocated_posts"]
            if cid in future_realized:
                tot_real += future_realized[cid] * posts
                covered += 1
        return int(round(tot_real)), covered

    our_realized_views, our_covered = _realized_for_alloc(our_plan["allocations"])

    # Baseline plan: greedily buy the MOST-FOLLOWED creators with the same ₹10L budget
    most_followed = sorted(candidates, key=lambda c: c.follower_count_snapshot, reverse=True)
    naive_spend = 0
    naive_allocs = []
    for c in most_followed:
        if naive_spend + c.simulated_cost_per_post <= backtest_budget:
            naive_spend += c.simulated_cost_per_post
            naive_allocs.append(
                {
                    "creator_id": c.creator_id,
                    "allocated_posts": 1,
                    "allocated_spend_inr": c.simulated_cost_per_post,
                    "follower_count_snapshot": c.follower_count_snapshot,
                }
            )
    naive_realized_views, naive_covered = _realized_for_alloc(naive_allocs)
    lift_vs_naive_pct = (
        ((our_realized_views - naive_realized_views) / max(naive_realized_views, 1)) * 100.0
    )

    metrics = {
        "split": {
            "train_rows": int(len(train_df)),
            "cal_rows": int(len(cal_df)),
            "test_rows": int(len(test_df)),
            "train_end": str(train_df["publish_time"].max().date()),
            "test_start": str(test_df["publish_time"].min().date()),
            "test_end": str(test_df["publish_time"].max().date()),
        },
        "baselines": {
            "trained_gbrt": {
                "mae_log": round(_mae_log(y_true_log, model_log), 4),
                "rmse_log": round(_rmse_log(y_true_log, model_log), 4),
                "mape_pct": round(_mape_views(y_true_views, p50_views), 1),
            },
            "recent_3post_avg": {
                "mae_log": round(_mae_log(y_true_log, recent_avg_log), 4),
                "rmse_log": round(_rmse_log(y_true_log, recent_avg_log), 4),
                "mape_pct": round(_mape_views(y_true_views, recent_avg_views), 1),
            },
            "llm_heuristic_proxy": {
                "mae_log": round(_mae_log(y_true_log, llm_proxy_log), 4),
                "rmse_log": round(_rmse_log(y_true_log, llm_proxy_log), 4),
                "mape_pct": round(_mape_views(y_true_views, llm_proxy_views), 1),
            },
        },
        "calibration": {
            "target_coverage_pct": 80.0,
            "empirical_coverage_pct": round(empirical_coverage_pct, 1),
            "below_p10_pct": round(below_p10_pct, 1),
            "above_p90_pct": round(above_p90_pct, 1),
            "median_relative_width": round(median_rel_width, 2),
            "conformal_q_hat": round(float(model.q_hat), 3),
        },
        "backtest": {
            "budget_inr": backtest_budget,
            "our_plan_spend_inr": int(our_plan["total_spend_inr"]),
            "our_plan_creators": int(our_plan["total_creators_selected"]),
            "our_plan_covered_in_test": int(our_covered),
            "our_plan_realized_views": our_realized_views,
            "most_followed_spend_inr": int(naive_spend),
            "most_followed_creators": int(len(naive_allocs)),
            "most_followed_covered_in_test": int(naive_covered),
            "most_followed_realized_views": naive_realized_views,
            "realized_lift_pct": round(lift_vs_naive_pct, 1),
        },
        "top_features": model.top_features(8),
        "leakage_audit": [
            "All rolling/expanding creator stats use strictly shift(1) prior posts only.",
            "Topic momentum features use strictly prior posts before target publish_time.",
            "follower_count_snapshot is EXCLUDED from ML model features and used ONLY for the naive 'most-followed' baseline comparison.",
            "Creator prices are SIMULATED (CPM-based) and explicitly labeled SIMULATED everywhere.",
        ],
    }

    # --- Plot 1: Baseline Comparison (Log-Scale MAE) ---
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
    labels = ["Trained GBRT\n(Influencer Intel)", "Recent 3-Post\nAverage Baseline", "LLM-Style\nHeuristic Proxy"]
    vals = [
        metrics["baselines"]["trained_gbrt"]["mae_log"],
        metrics["baselines"]["recent_3post_avg"]["mae_log"],
        metrics["baselines"]["llm_heuristic_proxy"]["mae_log"],
    ]
    colors = ["#4F46E5", "#94A3B8", "#CBD5E1"]
    bars = ax.bar(labels, vals, color=colors, width=0.52, edgecolor="none")
    ax.set_ylabel("MAE on log(1 + views)  (lower is better)", fontsize=9.5, color="#334155")
    ax.set_title("Check 2: Future-Post Prediction Error vs Baselines", fontsize=11, fontweight="bold", color="#0F172A", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1E293B")
    plt.tight_layout()
    fig.savefig(out_dir / "baseline_comparison.png")
    plt.close(fig)

    # --- Plot 2: 80% Conformal Interval Calibration ---
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
    idx_sample = np.linspace(0, len(y_true_views) - 1, min(36, len(y_true_views))).astype(int)
    x_pos = np.arange(len(idx_sample))
    order = np.argsort(p50_views[idx_sample])
    s_idx = idx_sample[order]
    lo = np.log1p(p10_views[s_idx])
    hi = np.log1p(p90_views[s_idx])
    mid = np.log1p(p50_views[s_idx])
    actual = np.log1p(y_true_views[s_idx])
    hit = (y_true_views[s_idx] >= p10_views[s_idx]) & (y_true_views[s_idx] <= p90_views[s_idx])

    ax.fill_between(x_pos, lo, hi, color="#4F46E5", alpha=0.18, label="Predicted 80% Conformal Range")
    ax.plot(x_pos, mid, color="#4F46E5", linewidth=1.6, label="Predicted p50")
    ax.scatter(x_pos[hit], actual[hit], color="#10B981", s=24, zorder=4, label="Actual (Inside 80% Range)")
    ax.scatter(x_pos[~hit], actual[~hit], color="#EF4444", marker="x", s=34, zorder=5, label="Actual (Outside Range)")
    ax.set_xlabel("Held-out future posts (sorted by predicted views)", fontsize=9, color="#334155")
    ax.set_ylabel("log(1 + views)", fontsize=9.5, color="#334155")
    ax.set_title(f"Check 3: 80% Interval Calibration (Actual Coverage: {empirical_coverage_pct:.1f}%)", fontsize=11, fontweight="bold", color="#0F172A", pad=12)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_dir / "calibration.png")
    plt.close(fig)

    # --- Plot 3: Budget Backtest (Our Plan vs Most-Followed) ---
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
    b_labels = ["Spend It Right\n(3 Agents + OR-Tools)", "Naive Baseline\n(Most-Followed Creators)"]
    b_vals = [our_realized_views / 1e6, naive_realized_views / 1e6]
    b_colors = ["#10B981", "#94A3B8"]
    bars = ax.bar(b_labels, b_vals, color=b_colors, width=0.46)
    ax.set_ylabel("Realized Future Views (Millions)", fontsize=9.5, color="#334155")
    ax.set_title(f"Check 4: ₹10L Budget Backtest on Held-Out Future Posts ({lift_vs_naive_pct:+.1f}% Lift)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, b_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(b_vals) * 0.03, f"{v:.2f}M", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")
    plt.tight_layout()
    fig.savefig(out_dir / "backtest_budget.png")
    plt.close(fig)

    return metrics
