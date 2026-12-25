"""
Data ingestion, creator anonymization, and zero-leakage temporal feature engineering.

Supports:
1. Real public YouTube India Trending dataset: data/INvideos.csv (+ optional data/IN_category_id.json)
2. Fallback clearly-labeled SIMULATED_DEV_DATASET for offline pipeline verification when INvideos.csv
   is not yet placed in data/. All outputs carry data_source="REAL_PUBLIC" or "SIMULATED_DEV".
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

CATEGORY_MAP_DEFAULT: Dict[int, str] = {
    1: "Film & Animation",
    2: "Autos & Vehicles",
    10: "Music",
    15: "Pets & Animals",
    17: "Sports",
    19: "Travel & Events",
    20: "Gaming",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
    29: "Nonprofits & Activism",
    30: "Movies",
}

TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "skincare": ["sunscreen", "skincare", "skin", "spf", "glow", "acne", "routine", "serum", "moisturizer", "beauty", "makeup"],
    "college_lifestyle": ["college", "hostel", "student", "campus", "exam", "semester", "dorm", "study", "fresher", "vlog"],
    "fitness_health": ["workout", "gym", "fitness", "protein", "health", "yoga", "running", "diet", "wellness"],
    "tech_gadgets": ["phone", "laptop", "review", "unboxing", "tech", "gadget", "app", "ai", "camera", "setup"],
    "fashion_style": ["outfit", "fashion", "style", "haul", "summer", "thrift", "lookbook", "wardrobe", "grwm"],
    "food_cooking": ["recipe", "food", "street food", "cooking", "cafe", "snack", "breakfast", "dessert"],
    "finance_career": ["money", "finance", "invest", "saving", "career", "internship", "resume", "salary", "side hustle"],
    "entertainment_comedy": ["comedy", "sketch", "prank", "funny", "meme", "reaction", "challenge", "roast"],
    "travel": ["travel", "trip", "goa", "manali", "weekend", "roadtrip", "solo", "backpacking"],
}

RISK_KEYWORDS = [
    "scam", "exposed", "controversy", "fight", "leaked", "gambling", "betting",
    "casino", "fake", "giveaway", "free iphone", "18+", "banned", "clickbait",
]


def _anonymize_channel(raw_name: str, salt: str = "encode2027_spend_it_right") -> str:
    digest = hashlib.sha256(f"{salt}:{raw_name.strip().lower()}".encode("utf-8")).hexdigest()
    return digest[:10]


def _extract_topic(title: str, tags: str, category_name: str) -> str:
    text = f"{title} {tags}".lower()
    best_topic = None
    best_hits = 0
    for topic, kws in TOPIC_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in text)
        if hits > best_hits:
            best_hits = hits
            best_topic = topic
    if best_topic:
        return best_topic
    cat = category_name.lower()
    if "howto" in cat or "style" in cat:
        return "skincare"
    if "science" in cat or "tech" in cat:
        return "tech_gadgets"
    if "education" in cat:
        return "college_lifestyle"
    if "comedy" in cat:
        return "entertainment_comedy"
    if "travel" in cat:
        return "travel"
    if "sport" in cat:
        return "fitness_health"
    return "entertainment_comedy"


def _load_category_map(data_dir: Path) -> Dict[int, str]:
    cat_file = data_dir / "IN_category_id.json"
    if not cat_file.exists():
        return CATEGORY_MAP_DEFAULT.copy()
    try:
        with open(cat_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        mapping = CATEGORY_MAP_DEFAULT.copy()
        for item in payload.get("items", []):
            cid = int(item["id"])
            mapping[cid] = item["snippet"]["title"]
        return mapping
    except Exception:
        return CATEGORY_MAP_DEFAULT.copy()


def _generate_dev_dataset(seed: int = 42) -> pd.DataFrame:
    """
    Generate a clearly-labeled SIMULATED_DEV_DATASET solely so the codebase,
    ML pipeline, conformal calibration, OR-Tools optimizer, and web UI can be
    end-to-end verified before the user drops real data/INvideos.csv into data/.
    """
    rng = np.random.default_rng(seed)
    n_creators = 42
    topics = list(TOPIC_KEYWORDS.keys())
    topic_pool = [
        "skincare", "skincare", "skincare", "skincare", "skincare", "skincare",
        "college_lifestyle", "college_lifestyle", "college_lifestyle", "college_lifestyle", "college_lifestyle",
        "fashion_style", "fashion_style", "fashion_style", "fashion_style",
        "fitness_health", "fitness_health", "fitness_health",
        "tech_gadgets", "tech_gadgets", "tech_gadgets", "tech_gadgets",
        "entertainment_comedy", "entertainment_comedy", "entertainment_comedy", "entertainment_comedy",
        "food_cooking", "food_cooking", "food_cooking",
        "travel", "travel", "travel",
        "finance_career", "finance_career", "finance_career",
    ]
    start_date = pd.Timestamp("2026-07-01 00:00:00", tz="UTC")
    rows = []

    for c_idx in range(n_creators):
        cid = f"Creator_{c_idx + 1:03d}"
        primary_topic = topic_pool[c_idx % len(topic_pool)]
        # Mix of nano/micro/mid/macro creators
        tier_roll = rng.random()
        if tier_roll < 0.35:
            base_log_views = rng.uniform(10.0, 11.2)   # ~22k - 73k views
            follower_est = int(np.exp(base_log_views) * rng.uniform(1.8, 3.2))
        elif tier_roll < 0.72:
            base_log_views = rng.uniform(11.2, 12.6)   # ~73k - 300k views
            follower_est = int(np.exp(base_log_views) * rng.uniform(2.0, 4.0))
        else:
            base_log_views = rng.uniform(12.6, 14.0)   # ~300k - 1.2M views
            follower_est = int(np.exp(base_log_views) * rng.uniform(2.8, 6.5))

        base_eng_rate = rng.uniform(0.025, 0.085)
        is_rising = c_idx in {2, 5, 9, 14, 19, 24, 31, 37}
        is_declining = c_idx in {4, 11, 22, 33}
        is_suspicious = c_idx in {7, 16, 29}  # High trend topic or views, unusual comment/view ratio
        is_offbrand = c_idx in {12, 27}       # Risky keywords in titles
        is_high_var = c_idx in {8, 21}        # Very erratic views

        n_posts = int(rng.integers(14, 28))
        days_offsets = np.sort(rng.uniform(0, 168, size=n_posts))

        for p_idx, d_off in enumerate(days_offsets):
            pub_ts = start_date + pd.Timedelta(days=float(d_off), hours=float(rng.uniform(6, 22)))
            week_idx = d_off / 7.0

            # Topic-level real temporal drift (for Trend Scout to forecast!)
            topic_drift = 0.0
            if primary_topic == "skincare":
                topic_drift = 0.032 * week_idx  # surging
            elif primary_topic == "college_lifestyle":
                topic_drift = 0.024 * week_idx  # growing
            elif primary_topic == "fashion_style":
                topic_drift = 0.015 * week_idx  # growing
            elif primary_topic == "fitness_health":
                topic_drift = 0.008 * week_idx  # steady/growing
            elif primary_topic == "entertainment_comedy":
                topic_drift = -0.014 * week_idx  # cooling
            elif primary_topic == "tech_gadgets":
                topic_drift = 0.003 * week_idx  # steady

            # Creator trajectory
            creator_drift = 0.0
            if is_rising:
                creator_drift = 0.048 * week_idx
            elif is_declining:
                creator_drift = -0.035 * week_idx

            # Content timing & format effects
            is_weekend = 1 if pub_ts.dayofweek >= 5 else 0
            tutorial_flag = 1 if (primary_topic in {"skincare", "college_lifestyle", "tech_gadgets", "fitness_health"} and rng.random() < 0.65) else 0
            noise_scale = 0.58 if is_high_var else 0.24

            log_views = (
                base_log_views
                + topic_drift
                + creator_drift
                + 0.14 * tutorial_flag
                + 0.08 * is_weekend
                + rng.normal(0.0, noise_scale)
            )
            views = max(1500, int(np.exp(log_views)))

            # Suspicious spike pattern on recent posts
            if is_suspicious and p_idx >= n_posts - 4:
                views = int(views * rng.uniform(3.2, 5.1))
                eng_rate = rng.uniform(0.002, 0.005)
                comment_ratio = rng.uniform(0.0001, 0.0003)
            else:
                eng_rate = max(0.008, base_eng_rate + rng.normal(0.0, 0.009))
                comment_ratio = max(0.0008, eng_rate * rng.uniform(0.05, 0.14))

            likes = max(10, int(views * eng_rate))
            comments = max(1, int(views * comment_ratio))
            dislikes = max(0, int(likes * rng.uniform(0.01, 0.05)))

            # Build realistic title & tags
            if tutorial_flag:
                title = f"My 5-step {primary_topic.replace('_', ' ')} tutorial for college students?"
            else:
                title = f"{primary_topic.replace('_', ' ').title()} daily update part {p_idx + 1}"
            if is_offbrand and p_idx % 2 == 0:
                title = f"SHOCKING controversy & betting scam exposed! {primary_topic}"

            tags = f"{primary_topic}|india|viral|2026"
            if primary_topic == "skincare":
                tags += "|sunscreen|spf|skincare|college"
            elif primary_topic == "college_lifestyle":
                tags += "|college|student|hostel|sunscreen"

            rows.append({
                "video_id": f"vid_{c_idx:03d}_{p_idx:03d}",
                "creator_id": cid,
                "category_id": 26 if primary_topic in {"skincare", "fashion_style"} else 24,
                "category_name": "Howto & Style" if primary_topic in {"skincare", "fashion_style"} else "Entertainment",
                "topic": primary_topic,
                "publish_time": pub_ts,
                "trending_date": pub_ts + pd.Timedelta(days=2),
                "title": title,
                "tags": tags,
                "views": views,
                "likes": likes,
                "dislikes": dislikes,
                "comment_count": comments,
                "comments_disabled": False,
                "ratings_disabled": False,
                "follower_count_snapshot": follower_est,
                "is_tutorial": tutorial_flag,
            })

    df = pd.DataFrame(rows)
    df.attrs["data_source"] = "SIMULATED_DEV"
    return df


def load_posts(data_dir: str | Path = "data") -> Tuple[pd.DataFrame, str]:
    """Load real INvideos.csv if available, otherwise fall back to clearly labeled SIMULATED_DEV."""
    data_path = Path(data_dir)
    real_csv = data_path / "INvideos.csv"
    if real_csv.exists():
        cat_map = _load_category_map(data_path)
        raw = pd.read_csv(real_csv, encoding="latin-1", low_memory=False)
        # Keep the latest snapshot per video_id for final realized views/likes
        raw["publish_time"] = pd.to_datetime(raw["publish_time"], errors="coerce", utc=True)
        raw = raw.dropna(subset=["publish_time", "channel_title", "views"]).copy()
        raw["views"] = pd.to_numeric(raw["views"], errors="coerce").fillna(0).clip(lower=1)
        raw["likes"] = pd.to_numeric(raw.get("likes", 0), errors="coerce").fillna(0).clip(lower=0)
        raw["dislikes"] = pd.to_numeric(raw.get("dislikes", 0), errors="coerce").fillna(0).clip(lower=0)
        raw["comment_count"] = pd.to_numeric(raw.get("comment_count", 0), errors="coerce").fillna(0).clip(lower=0)
        raw["category_id"] = pd.to_numeric(raw.get("category_id", 24), errors="coerce").fillna(24).astype(int)

        raw = raw.sort_values(["video_id", "trending_date"]).drop_duplicates(subset=["video_id"], keep="last")
        raw["title"] = raw["title"].fillna("").astype(str)
        raw["tags"] = raw.get("tags", "").fillna("").astype(str)
        raw["category_name"] = raw["category_id"].map(cat_map).fillna("Other")
        raw["topic"] = [
            _extract_topic(t, tg, cn)
            for t, tg, cn in zip(raw["title"], raw["tags"], raw["category_name"])
        ]

        # Filter to creators with >= 5 posts so trailing features & baselines are meaningful
        counts = raw["channel_title"].value_counts()
        eligible_channels = counts[counts >= 5].index
        raw = raw[raw["channel_title"].isin(eligible_channels)].copy()

        # Deterministically anonymize creator names (NEVER expose real channel names!)
        unique_channels = sorted(raw["channel_title"].unique())
        anon_map = {ch: f"Creator_{i + 1:03d}" for i, ch in enumerate(unique_channels)}
        raw["creator_id"] = raw["channel_title"].map(anon_map)
        raw["comments_disabled"] = raw.get("comments_disabled", False).astype(bool)
        raw["ratings_disabled"] = raw.get("ratings_disabled", False).astype(bool)
        raw["is_tutorial"] = raw["title"].str.lower().str.contains(
            r"how to|tutorial|guide|tips|routine|step|review", regex=True
        ).astype(int)
        # Note: INvideos.csv does not contain historical follower counts; we record a transparent
        # snapshot proxy from peak historical views for the "most-followed" baseline comparison.
        peak_views = raw.groupby("creator_id")["views"].transform("max")
        raw["follower_count_snapshot"] = (peak_views * 1.4).astype(int)

        keep_cols = [
            "video_id", "creator_id", "category_id", "category_name", "topic",
            "publish_time", "title", "tags", "views", "likes", "dislikes",
            "comment_count", "comments_disabled", "ratings_disabled",
            "follower_count_snapshot", "is_tutorial",
        ]
        return raw[keep_cols].sort_values("publish_time").reset_index(drop=True), "REAL_PUBLIC"

    df = _generate_dev_dataset()
    return df.sort_values("publish_time").reset_index(drop=True), "SIMULATED_DEV"


def build_zero_leakage_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build strictly causal (pre-post) features using ONLY posts published BEFORE each post's publish_time.
    Any column computed later (like follower_count_snapshot) is explicitly EXCLUDED from model features.
    """
    work = df.sort_values(["creator_id", "publish_time"]).reset_index(drop=True).copy()
    work["log_views"] = np.log1p(work["views"].astype(float))
    work["eng_rate"] = (work["likes"] + work["comment_count"]) / np.maximum(work["views"], 1.0)
    work["comment_ratio"] = work["comment_count"] / np.maximum(work["views"], 1.0)
    work["title_len"] = work["title"].str.len().astype(float)
    work["has_question"] = work["title"].str.contains(r"\?", regex=True).astype(float)
    work["has_number"] = work["title"].str.contains(r"\d", regex=True).astype(float)
    work["upper_ratio"] = work["title"].apply(
        lambda s: sum(1 for ch in s if ch.isupper()) / max(len(s), 1)
    )
    work["tag_count"] = work["tags"].apply(
        lambda s: 0.0 if s in ("", "[none]") else float(len(str(s).split("|")))
    )
    work["is_weekend"] = (work["publish_time"].dt.dayofweek >= 5).astype(float)
    hour = work["publish_time"].dt.hour.astype(float)
    work["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    work["risk_kw_hit"] = work["title"].str.lower().apply(
        lambda s: float(any(kw in s for kw in RISK_KEYWORDS))
    )

    # Shifted (strictly prior!) creator statistics
    grp = work.groupby("creator_id", sort=False)
    work["prev_post_count"] = grp.cumcount().astype(float)
    work["prev_log_views_mean3"] = grp["log_views"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    work["prev_log_views_mean5"] = grp["log_views"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    work["prev_log_views_all"] = grp["log_views"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    work["prev_log_views_std5"] = grp["log_views"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).std()
    ).fillna(0.35)
    work["prev_momentum"] = (work["prev_log_views_mean3"] - work["prev_log_views_all"]).fillna(0.0)
    work["prev_eng_rate_mean5"] = grp["eng_rate"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    work["prev_comment_ratio_mean5"] = grp["comment_ratio"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    work["prev_days_since_post"] = grp["publish_time"].transform(
        lambda s: s.diff().dt.total_seconds() / 86400.0
    ).fillna(7.0).clip(0.1, 90.0)

    # Causal topic-level expanding median/mean (only posts strictly before current row date)
    work = work.sort_values("publish_time").reset_index(drop=True)
    tgrp = work.groupby("topic", sort=False)
    work["topic_prev_log_views_mean10"] = tgrp["log_views"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    work["topic_prev_log_views_all"] = tgrp["log_views"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    work["topic_momentum"] = (
        work["topic_prev_log_views_mean10"] - work["topic_prev_log_views_all"]
    ).fillna(0.0)

    # Drop each creator's very first post from modeling rows (no prior history yet)
    work = work.dropna(subset=["prev_log_views_mean3", "topic_prev_log_views_mean10"]).copy()
    work["topic_prev_log_views_mean10"] = work["topic_prev_log_views_mean10"].fillna(work["log_views"].median())
    work["prev_eng_rate_mean5"] = work["prev_eng_rate_mean5"].fillna(work["eng_rate"].median())
    work["prev_comment_ratio_mean5"] = work["prev_comment_ratio_mean5"].fillna(work["comment_ratio"].median())

    return work.sort_values("publish_time").reset_index(drop=True)


def estimate_simulated_price_inr(median_views: float, engagement_rate: float) -> int:
    """
    SIMULATED sponsorship price per post in INR (clearly labeled SIMULATED everywhere).
    Realistic Indian creator CPM band: ₹240 - ₹480 per 1,000 median views, adjusted by engagement.
    """
    cpm = 240.0 + min(240.0, engagement_rate * 3200.0)
    raw_fee = (max(median_views, 1000.0) / 1000.0) * cpm
    # Tier-round to clean ₹5,000 steps and clamp
    rounded = int(round(raw_fee / 5000.0) * 5000)
    return int(np.clip(rounded, 20000, 350000))


def temporal_split(df: pd.DataFrame, train_frac: float = 0.70, cal_frac: float = 0.12) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological Train / Calibration / Test split — zero random shuffling."""
    ordered = df.sort_values("publish_time").reset_index(drop=True)
    n = len(ordered)
    i_train = int(n * train_frac)
    i_cal = int(n * (train_frac + cal_frac))
    return (
        ordered.iloc[:i_train].copy(),
        ordered.iloc[i_train:i_cal].copy(),
        ordered.iloc[i_cal:].copy(),
    )
