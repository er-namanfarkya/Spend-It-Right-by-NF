"""
Campaign Auditor Agent — Detects unusual metric patterns and classifies brand-fit/safety.
Follows Live2.ai Problem Statement ethics rule strictly:
  "Suspicious numbers are something to check, not an accusation."
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List

import numpy as np
import pandas as pd


@dataclass
class AuditResult:
    creator_id: str
    status: str               # CLEAR | REVIEW_SUGGESTED | HIGH_VARIANCE | OFF_BRAND
    trust_multiplier: float   # Applied when settling disagreements with Trend Scout / Intel
    flags: List[str]
    summary: str

    def to_dict(self) -> dict:
        return asdict(self)


class CampaignAuditor:
    """Rule + robust-statistics anomaly detector and brand-fit classifier."""

    def __init__(self) -> None:
        self.global_eng_median: float = 0.03
        self.global_comment_median: float = 0.003
        self.global_comment_mad: float = 0.002

    def fit(self, train_df: pd.DataFrame) -> "CampaignAuditor":
        self.global_eng_median = float(train_df["eng_rate"].median())
        self.global_comment_median = float(train_df["comment_ratio"].median())
        mad = float(np.median(np.abs(train_df["comment_ratio"] - self.global_comment_median)))
        self.global_comment_mad = max(mad, 0.0005)
        return self

    def audit_creator(self, creator_posts: pd.DataFrame, target_keywords: List[str] | None = None) -> AuditResult:
        cid = str(creator_posts["creator_id"].iloc[0])
        flags: List[str] = []
        recent = creator_posts.sort_values("publish_time").tail(6)
        hist = creator_posts.sort_values("publish_time")

        # 1. Sudden view spike accompanied by unusually low comment-to-view ratio (bot/boost check)
        if len(hist) >= 5:
            hist_med_views = float(hist["views"].iloc[:-3].median()) if len(hist) > 6 else float(hist["views"].median())
            recent_max = float(recent["views"].max())
            recent_comment_ratio = float(recent["comment_ratio"].median())
            if hist_med_views > 0 and recent_max / hist_med_views >= 3.0 and recent_comment_ratio < 0.0007:
                flags.append(
                    f"Recent peak views are {recent_max / hist_med_views:.1f}x historical median while comment ratio dropped to {recent_comment_ratio * 100:.2f}% — worth manual verification."
                )

        # 2. Abnormally low engagement rate across recent posts
        recent_eng = float(recent["eng_rate"].median())
        if recent_eng < 0.007:
            flags.append(
                f"Recent engagement rate ({recent_eng * 100:.2f}%) is far below dataset median ({self.global_eng_median * 100:.2f}%)."
            )

        # 3. Disabled comments/ratings transparency check
        if bool(recent["comments_disabled"].any()):
            flags.append("Comments are disabled on one or more recent posts; audience quality cannot be verified.")

        # 4. Brand-safety keyword screening
        risk_rate = float(hist["risk_kw_hit"].mean())
        off_brand = False
        if risk_rate >= 0.25:
            off_brand = True
            flags.append(
                f"Brand-fit review: {int(round(risk_rate * 100))}% of titles contain sensitive/controversial keywords."
            )

        # 5. High view volatility (wide uncertainty even if authentic)
        log_std = float(recent["log_views"].std()) if len(recent) >= 3 else 0.35
        high_var = log_std >= 0.50
        if high_var:
            flags.append(
                f"High performance variance (recent log-view σ = {log_std:.2f}); outcomes are less predictable."
            )

        # 6. Small sample size warning (honest uncertainty!)
        if len(hist) < 8:
            flags.append(f"Only {len(hist)} historical posts tracked; reach estimate carries wider uncertainty.")

        # Determine unified status & conservative trust multiplier
        if off_brand:
            status = "OFF_BRAND"
            trust_mult = 0.25
            summary = "Brand-safety concern detected; excluded by default unless manager overrides."
        elif any("manual verification" in f or "far below dataset median" in f for f in flags):
            status = "REVIEW_SUGGESTED"
            trust_mult = 0.62
            summary = "Unusual engagement pattern to check (not an accusation). Conservative cap applied if selected."
        elif high_var:
            status = "HIGH_VARIANCE"
            trust_mult = 0.85
            summary = "Authentic signals, but swings widely post-to-post."
        else:
            status = "CLEAR"
            trust_mult = 1.0
            summary = "Consistent engagement patterns and clean brand-fit signals."

        return AuditResult(
            creator_id=cid,
            status=status,
            trust_multiplier=trust_mult,
            flags=flags,
            summary=summary,
        )
