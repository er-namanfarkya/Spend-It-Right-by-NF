"""
Orchestrator — Unifies Trend Scout, Influencer Intel, and Campaign Auditor into ONE plan.
Solves exact creator-post budget allocation via Google OR-Tools Integer Programming (SCIP/CBC).
Includes explicit disagreement resolution and natural-language goal + pushback handling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp

from src.agents.campaign_auditor import AuditResult, CampaignAuditor
from src.agents.influencer_intel import ConformalGBRT
from src.agents.trend_scout import TopicForecast, TrendScout
from src.data_pipeline import TOPIC_KEYWORDS, estimate_simulated_price_inr


@dataclass
class CreatorCandidate:
    creator_id: str
    primary_topic: str
    post_count: int
    median_views: int
    recent_eng_rate: float
    simulated_cost_per_post: int
    # Trend Scout
    trend_status: str
    trend_growth_pct: float
    trend_multiplier: float
    trend_confidence: str
    # Influencer Intel (trained ML model + conformal 80% CI)
    pred_p10: int
    pred_p50: int
    pred_p90: int
    lift_vs_usual_pct: float
    # Campaign Auditor
    audit_status: str
    audit_trust_mult: float
    audit_flags: List[str]
    audit_summary: str
    # Disagreement & unified scoring
    has_disagreement: bool
    disagreement_note: str
    max_posts_allowed: int
    effective_score_per_post: float
    topic_relevance: float
    plain_reason: str
    uncertainty_note: str
    follower_count_snapshot: int

    def to_dict(self) -> dict:
        return asdict(self)


def parse_goal_text(goal_text: str, default_budget: int = 1_000_000) -> dict:
    """
    Deterministic plain-language parser for campaign goals & pushbacks.
    Extracts budget (supports lakh, L, k, commas, ₹), inferred topics, and actions.
    """
    text = goal_text.strip()
    low = text.lower()

    # Budget extraction
    budget = default_budget
    m_lakh = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lac|l)\b", low)
    m_num = re.search(r"(?:₹|rs\.?|inr)\s*([\d,]+)", low)
    m_plain_budget = re.search(r"\b(\d{1,2},\d{2},\d{3}|\d{5,7})\b", text)
    if m_lakh:
        budget = int(round(float(m_lakh.group(1)) * 100_000))
    elif m_num:
        budget = int(m_num.group(1).replace(",", ""))
    elif m_plain_budget:
        budget = int(m_plain_budget.group(1).replace(",", ""))

    # Topic inference
    matched_topics: List[str] = []
    for topic, kws in TOPIC_KEYWORDS.items():
        if any(kw in low for kw in kws) or topic.replace("_", " ") in low:
            matched_topics.append(topic)
    if not matched_topics:
        matched_topics = ["skincare", "college_lifestyle"]

    # Detect risk preference
    conservative = any(w in low for w in ["safe", "reliable", "low risk", "verified", "conservative"])
    aggressive = any(w in low for w in ["growth", "viral", "aggressive", "high upside", "bold"])

    # Detect creator IDs mentioned for pushback
    mentioned_creators = [c.upper().replace("CREATOR_", "Creator_") for c in re.findall(r"creator_\d{3}", low)]

    return {
        "raw_goal": text,
        "budget_inr": max(50_000, min(budget, 50_000_000)),
        "inferred_topics": matched_topics,
        "risk_profile": "conservative" if conservative else ("aggressive" if aggressive else "balanced"),
        "mentioned_creators": mentioned_creators,
    }


def build_candidates(
    hist_df: pd.DataFrame,
    trend_scout: TrendScout,
    intel_model: ConformalGBRT,
    auditor: CampaignAuditor,
    inferred_topics: List[str],
    risk_profile: str = "balanced",
) -> List[CreatorCandidate]:
    """Evaluate every creator using all 3 agents and flag disagreements transparently."""
    latest_rows = []
    creator_groups = {}
    for cid, grp in hist_df.groupby("creator_id"):
        g = grp.sort_values("publish_time")
        creator_groups[cid] = g
        latest_rows.append(g.iloc[-1].copy())

    latest_df = pd.DataFrame(latest_rows).reset_index(drop=True)
    p10_arr, p50_arr, p90_arr = intel_model.predict_interval(latest_df)

    # Risk weighting on prediction interval
    if risk_profile == "conservative":
        w_p10, w_p50, w_p90 = 0.55, 0.40, 0.05
    elif risk_profile == "aggressive":
        w_p10, w_p50, w_p90 = 0.05, 0.55, 0.40
    else:
        w_p10, w_p50, w_p90 = 0.25, 0.55, 0.20

    candidates: List[CreatorCandidate] = []
    for i, row in latest_df.iterrows():
        cid = str(row["creator_id"])
        g = creator_groups[cid]
        topic = str(row["topic"])
        post_count = int(len(g))
        median_views = int(g["views"].median())
        recent_eng = float(g["eng_rate"].tail(5).mean())
        sim_cost = estimate_simulated_price_inr(median_views, recent_eng)

        # Agent 1: Trend Scout
        tf: TopicForecast = trend_scout.get(topic)

        # Agent 2: Influencer Intel
        p10 = int(round(max(1000, p10_arr[i])))
        p50 = int(round(max(p10, p50_arr[i])))
        p90 = int(round(max(p50, p90_arr[i])))
        usual_views = max(1.0, float(np.expm1(row["prev_log_views_all"])))
        lift_pct = round(((p50 - usual_views) / usual_views) * 100.0, 1)

        # Agent 3: Campaign Auditor
        audit: AuditResult = auditor.audit_creator(g)

        # Topic relevance (soft boost, not a rigid filter!)
        if topic in inferred_topics:
            topic_rel = 1.25
        elif any(t.split("_")[0] in str(row["tags"]).lower() for t in inferred_topics):
            topic_rel = 1.12
        else:
            topic_rel = 0.85

        # Explicit conflict/disagreement detection & resolution
        has_disagreement = False
        disagreement_note = ""
        max_posts = 2
        if audit.status == "OFF_BRAND":
            max_posts = 0
            has_disagreement = tf.status in ("SURGING", "GROWING") or lift_pct > 10
            if has_disagreement:
                disagreement_note = (
                    f"Conflict settled: Trend Scout sees {tf.topic.replace('_', ' ')} as {tf.status} "
                    f"({tf.weekly_growth_pct:+.1f}%/wk), but Campaign Auditor flagged brand-safety risk. "
                    f"Excluded by default to protect brand equity."
                )
        elif audit.status == "REVIEW_SUGGESTED":
            max_posts = 1  # Conservative test-post cap!
            if tf.status in ("SURGING", "GROWING") or lift_pct >= 5:
                has_disagreement = True
                disagreement_note = (
                    f"Conflict settled: Trend Scout says {tf.topic.replace('_', ' ')} is {tf.status} "
                    f"({tf.weekly_growth_pct:+.1f}%/wk) & Intel predicts {lift_pct:+.1f}% vs usual, "
                    f"but Auditor noted unusual metrics to check. Applied {int((1 - audit.trust_multiplier)*100)}% "
                    f"confidence haircut and capped at 1 pilot post."
                )
        elif audit.status == "HIGH_VARIANCE":
            max_posts = 1
            if lift_pct >= 12:
                has_disagreement = True
                disagreement_note = (
                    f"Conflict settled: Intel sees upside ({lift_pct:+.1f}%), but Auditor flags high variance. "
                    f"Capped at 1 post to limit downside."
                )
        elif tf.status == "COOLING" and lift_pct >= 8:
            has_disagreement = True
            disagreement_note = (
                f"Minor conflict: Creator is beating their usual ({lift_pct:+.1f}%), even though "
                f"{tf.topic.replace('_', ' ')} is cooling ({tf.weekly_growth_pct:+.1f}%/wk). Kept eligible with "
                f"topic dampening."
            )

        risk_adj_views = w_p10 * p10 + w_p50 * p50 + w_p90 * p90
        eff_score = float(risk_adj_views * tf.forecast_multiplier * audit.trust_multiplier * topic_rel)

        # Plain-English colleague-style rationale (zero invented numbers!)
        rel_str = "matches your target theme" if topic_rel >= 1.1 else "adjacent category"
        plain_reason = (
            f"Back for {topic.replace('_', ' ')} ({rel_str}): ML model predicts ~{p50:,} views "
            f"(80% range {p10:,}–{p90:,}), which is {lift_pct:+.1f}% vs usual. "
            f"Trend is {tf.status.lower()} ({tf.weekly_growth_pct:+.1f}%/wk)."
        )
        spread_ratio = (p90 - p10) / max(p50, 1)
        if post_count < 10:
            uncertainty_note = f"Less certain on reach because only {post_count} prior posts are tracked."
        elif spread_ratio > 1.2:
            uncertainty_note = f"Wide 80% interval ({p10:,}–{p90:,}) due to past post volatility."
        else:
            uncertainty_note = f"Relatively steady historical track record ({post_count} posts)."

        candidates.append(
            CreatorCandidate(
                creator_id=cid,
                primary_topic=topic,
                post_count=post_count,
                median_views=median_views,
                recent_eng_rate=round(recent_eng, 4),
                simulated_cost_per_post=sim_cost,
                trend_status=tf.status,
                trend_growth_pct=tf.weekly_growth_pct,
                trend_multiplier=tf.forecast_multiplier,
                trend_confidence=tf.confidence,
                pred_p10=p10,
                pred_p50=p50,
                pred_p90=p90,
                lift_vs_usual_pct=lift_pct,
                audit_status=audit.status,
                audit_trust_mult=audit.trust_multiplier,
                audit_flags=audit.flags,
                audit_summary=audit.summary,
                has_disagreement=has_disagreement,
                disagreement_note=disagreement_note,
                max_posts_allowed=max_posts,
                effective_score_per_post=round(eff_score, 1),
                topic_relevance=topic_rel,
                plain_reason=plain_reason,
                uncertainty_note=uncertainty_note,
                follower_count_snapshot=int(row["follower_count_snapshot"]),
            )
        )
    return candidates


def solve_campaign_plan(
    candidates: List[CreatorCandidate],
    budget_inr: int,
    exclude_ids: Optional[List[str]] = None,
    force_include_ids: Optional[List[str]] = None,
    min_creators: int = 3,
) -> dict:
    """
    Solve exact integer programming knapsack via Google OR-Tools to allocate campaign budget.
    Also reports what was given up (top excluded/unfunded alternatives) & what could prove it wrong.
    """
    excludes = set(exclude_ids or [])
    forces = set(force_include_ids or [])

    solver = pywraplp.Solver.CreateSolver("SCIP")
    if not solver:
        solver = pywraplp.Solver.CreateSolver("CBC")

    # Decision variable x_i = number of sponsored posts for creator i (0, 1, or 2)
    x_vars = {}
    for c in candidates:
        ub = c.max_posts_allowed
        if c.creator_id in excludes:
            ub = 0
        elif c.creator_id in forces and ub == 0:
            ub = 1  # Manager explicit override
        x_vars[c.creator_id] = solver.IntVar(0, ub, f"posts_{c.creator_id}")

    # Budget constraint
    solver.Add(sum(c.simulated_cost_per_post * x_vars[c.creator_id] for c in candidates) <= budget_inr)

    # Encourage diversity if forcing is empty and budget permits
    y_vars = {}
    for c in candidates:
        y_vars[c.creator_id] = solver.BoolVar(f"pick_{c.creator_id}")
        solver.Add(x_vars[c.creator_id] >= y_vars[c.creator_id])
        solver.Add(x_vars[c.creator_id] <= max(1, c.max_posts_allowed) * y_vars[c.creator_id])

    if budget_inr >= 200_000 and len([c for c in candidates if c.max_posts_allowed > 0 and c.creator_id not in excludes]) >= min_creators:
        solver.Add(sum(y_vars[c.creator_id] for c in candidates) >= min_creators)

    # Force-include constraints (if affordable)
    for fid in forces:
        if fid in y_vars and fid not in excludes:
            fc = next((c for c in candidates if c.creator_id == fid), None)
            if fc and fc.simulated_cost_per_post <= budget_inr:
                solver.Add(x_vars[fid] >= 1)

    # Objective: maximize total risk-adjusted, trend-boosted, audit-discounted expected views
    solver.Maximize(sum(c.effective_score_per_post * x_vars[c.creator_id] for c in candidates))
    status = solver.Solve()

    allocations = []
    skipped = []
    total_spend = 0
    total_p10 = 0
    total_p50 = 0
    total_p90 = 0
    disagreements_surfaced = []

    if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        for c in candidates:
            posts = int(round(x_vars[c.creator_id].solution_value()))
            if posts > 0:
                spend = posts * c.simulated_cost_per_post
                total_spend += spend
                total_p10 += posts * c.pred_p10
                total_p50 += posts * c.pred_p50
                total_p90 += posts * c.pred_p90
                d = c.to_dict()
                d["allocated_posts"] = posts
                d["allocated_spend_inr"] = spend
                d["expected_views_p10"] = posts * c.pred_p10
                d["expected_views_p50"] = posts * c.pred_p50
                d["expected_views_p90"] = posts * c.pred_p90
                allocations.append(d)
                if c.has_disagreement:
                    disagreements_surfaced.append(
                        {"creator_id": c.creator_id, "note": c.disagreement_note, "action": f"Allocated {posts} post(s)"}
                    )
            else:
                reason = "Outranked on risk-adjusted views per rupee."
                if c.creator_id in excludes:
                    reason = "Excluded by manager override."
                elif c.audit_status == "OFF_BRAND":
                    reason = "Excluded by Campaign Auditor (brand-safety keyword flags)."
                elif c.simulated_cost_per_post > budget_inr:
                    reason = "Cost per post exceeds total budget."
                d = c.to_dict()
                d["skip_reason"] = reason
                skipped.append(d)
                if c.has_disagreement and c.audit_status in ("OFF_BRAND", "REVIEW_SUGGESTED"):
                    disagreements_surfaced.append(
                        {"creator_id": c.creator_id, "note": c.disagreement_note, "action": "Skipped / capped"}
                    )

    allocations.sort(key=lambda r: r["allocated_spend_inr"], reverse=True)
    skipped.sort(key=lambda r: r["pred_p50"], reverse=True)

    blended_cpm = round((total_spend / max(total_p50, 1)) * 1000.0, 1) if total_spend > 0 else 0.0
    what_given_up = [
        {
            "creator_id": s["creator_id"],
            "topic": s["primary_topic"],
            "pred_p50": s["pred_p50"],
            "simulated_cost_per_post": s["simulated_cost_per_post"],
            "skip_reason": s["skip_reason"],
        }
        for s in skipped[:5]
    ]

    what_could_prove_wrong = [
        "Creator pricing is SIMULATED (CPM-based); actual negotiation quotes could shift optimal ROI ranking.",
        "If a surging topic reverses before content goes live, Trend Scout multipliers will overstate upside.",
        "Follower/peak-view proxies are historical snapshots and not time-stamped before every older post.",
        "Unusual metric flags (REVIEW_SUGGESTED) require manual review — they are risk checks, not accusations.",
    ]

    return {
        "budget_inr": budget_inr,
        "total_spend_inr": total_spend,
        "unspent_inr": budget_inr - total_spend,
        "utilization_pct": round((total_spend / max(budget_inr, 1)) * 100.0, 1),
        "total_creators_selected": len(allocations),
        "total_posts": sum(a["allocated_posts"] for a in allocations),
        "expected_views_p10": total_p10,
        "expected_views_p50": total_p50,
        "expected_views_p90": total_p90,
        "blended_cpm_inr": blended_cpm,
        "allocations": allocations,
        "disagreements": disagreements_surfaced[:6],
        "what_given_up": what_given_up,
        "what_could_prove_wrong": what_could_prove_wrong,
        "solver_status": "OPTIMAL" if status == pywraplp.Solver.OPTIMAL else "FEASIBLE",
        "price_label": "SIMULATED_INR_CPM",
    }
