"""
Trend Scout Agent — Forecasts which topics are likely to grow in the coming weeks.
Uses strictly historical (pre-cutoff) weekly topic aggregates and linear momentum regression.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class TopicForecast:
    topic: str
    status: str              # SURGING | GROWING | STEADY | COOLING
    weekly_growth_pct: float
    confidence: str          # HIGH | MEDIUM | LOW
    recent_weekly_posts: float
    recent_median_views: int
    forecast_multiplier: float
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


class TrendScout:
    """Time-series momentum forecaster per content topic."""

    def __init__(self) -> None:
        self.forecasts: Dict[str, TopicForecast] = {}

    def fit(self, train_df: pd.DataFrame) -> "TrendScout":
        work = train_df.copy()
        work["week"] = work["publish_time"].dt.to_period("W").apply(lambda p: p.start_time)

        self.forecasts = {}
        for topic, grp in work.groupby("topic"):
            weekly = (
                grp.groupby("week")
                .agg(median_log_views=("log_views", "median"), post_count=("video_id", "count"))
                .sort_index()
                .reset_index()
            )
            n_weeks = len(weekly)
            recent_posts = float(weekly["post_count"].tail(4).mean()) if n_weeks else 0.0
            recent_views = int(np.expm1(weekly["median_log_views"].tail(4).median())) if n_weeks else 0

            if n_weeks < 3:
                self.forecasts[topic] = TopicForecast(
                    topic=topic,
                    status="STEADY",
                    weekly_growth_pct=0.0,
                    confidence="LOW",
                    recent_weekly_posts=round(recent_posts, 1),
                    recent_median_views=recent_views,
                    forecast_multiplier=1.0,
                    rationale=f"Only {n_weeks} weekly data points available; treating as steady baseline.",
                )
                continue

            x = np.arange(n_weeks, dtype=float)
            y = weekly["median_log_views"].to_numpy(dtype=float)
            slope, _, r_val, _, _ = stats.linregress(x, y)
            weekly_growth_pct = float((np.exp(slope) - 1.0) * 100.0)

            # Bounded forecast multiplier for next ~2-3 weeks
            mult = float(np.clip(np.exp(slope * 2.5), 0.85, 1.25))

            if weekly_growth_pct >= 2.2:
                status = "SURGING"
            elif weekly_growth_pct >= 0.8:
                status = "GROWING"
            elif weekly_growth_pct <= -0.8:
                status = "COOLING"
            else:
                status = "STEADY"

            if n_weeks >= 10 and abs(r_val) >= 0.35:
                confidence = "HIGH"
            elif n_weeks >= 6:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"

            direction = "upward" if weekly_growth_pct >= 0 else "downward"
            rationale = (
                f"{topic.replace('_', ' ').title()} shows {weekly_growth_pct:+.1f}% weekly median-view momentum "
                f"over {n_weeks} weeks ({direction} trend, R²={r_val**2:.2f}, {confidence.lower()} confidence)."
            )
            self.forecasts[topic] = TopicForecast(
                topic=topic,
                status=status,
                weekly_growth_pct=round(weekly_growth_pct, 2),
                confidence=confidence,
                recent_weekly_posts=round(recent_posts, 1),
                recent_median_views=recent_views,
                forecast_multiplier=round(mult, 3),
                rationale=rationale,
            )
        return self

    def get(self, topic: str) -> TopicForecast:
        if topic in self.forecasts:
            return self.forecasts[topic]
        return TopicForecast(
            topic=topic,
            status="STEADY",
            weekly_growth_pct=0.0,
            confidence="LOW",
            recent_weekly_posts=0.0,
            recent_median_views=0,
            forecast_multiplier=1.0,
            rationale="Insufficient topic history; neutral baseline applied.",
        )

    def all_sorted(self) -> List[TopicForecast]:
        return sorted(
            self.forecasts.values(),
            key=lambda f: f.weekly_growth_pct,
            reverse=True,
        )
