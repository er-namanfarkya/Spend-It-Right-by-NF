"""
Influencer Intel Agent — Real trained ML model (Pure NumPy/SciPy Residual Gradient Boosted Trees)
with Split Conformal Prediction for calibrated 80% prediction intervals [p10, p50, p90].

Key ML design choice:
Predicts next-post log1p(views) via RESIDUAL BOOSTING over the creator's trailing 3-post average
(`y_resid = log_views - prev_log_views_mean3`), so the model preserves creator scale without tree
quantization loss and learns genuine lift signals (momentum, topic drift, format, timing).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

FEATURE_COLS: List[str] = [
    "prev_log_views_mean3",
    "prev_log_views_mean5",
    "prev_log_views_all",
    "prev_log_views_std5",
    "prev_momentum",
    "prev_post_count",
    "prev_eng_rate_mean5",
    "prev_comment_ratio_mean5",
    "prev_days_since_post",
    "topic_prev_log_views_mean10",
    "topic_momentum",
    "is_tutorial",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "title_len",
    "has_question",
    "has_number",
    "upper_ratio",
    "tag_count",
]


@dataclass
class _TreeNode:
    is_leaf: bool
    value: float = 0.0
    feature_idx: int = -1
    threshold: float = 0.0
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None

    def predict_row(self, row: np.ndarray) -> float:
        if self.is_leaf:
            return self.value
        if row[self.feature_idx] <= self.threshold:
            return self.left.predict_row(row)  # type: ignore[union-attr]
        return self.right.predict_row(row)  # type: ignore[union-attr]

    def to_dict(self) -> dict:
        if self.is_leaf:
            return {"leaf": round(float(self.value), 6)}
        return {
            "f": int(self.feature_idx),
            "t": round(float(self.threshold), 6),
            "l": self.left.to_dict(),   # type: ignore[union-attr]
            "r": self.right.to_dict(),  # type: ignore[union-attr]
        }

    @classmethod
    def from_dict(cls, d: dict) -> "_TreeNode":
        if "leaf" in d:
            return cls(is_leaf=True, value=float(d["leaf"]))
        return cls(
            is_leaf=False,
            feature_idx=int(d["f"]),
            threshold=float(d["t"]),
            left=cls.from_dict(d["l"]),
            right=cls.from_dict(d["r"]),
        )


def _fit_regression_tree(
    X: np.ndarray,
    residuals: np.ndarray,
    depth: int,
    max_depth: int,
    min_samples_leaf: int,
    feature_importances: np.ndarray,
) -> _TreeNode:
    n_samples, n_features = X.shape
    mean_val = float(np.mean(residuals))
    if depth >= max_depth or n_samples < 2 * min_samples_leaf:
        return _TreeNode(is_leaf=True, value=mean_val)

    total_var = float(np.sum((residuals - mean_val) ** 2))
    if total_var < 1e-8:
        return _TreeNode(is_leaf=True, value=mean_val)

    best_gain = 0.0
    best_feat = -1
    best_thr = 0.0
    total_sum = float(np.sum(residuals))

    for f_idx in range(n_features):
        col = X[:, f_idx]
        uniq = np.unique(col)
        if len(uniq) <= 1:
            continue
        if len(uniq) > 16:
            thresholds = np.quantile(col, np.linspace(0.08, 0.92, 14))
        else:
            thresholds = (uniq[:-1] + uniq[1:]) / 2.0

        for thr in thresholds:
            left_mask = col <= thr
            n_left = int(np.sum(left_mask))
            n_right = n_samples - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue
            sum_left = float(np.sum(residuals[left_mask]))
            sum_right = total_sum - sum_left
            gain = (sum_left * sum_left / n_left) + (sum_right * sum_right / n_right) - (
                total_sum * total_sum / n_samples
            )
            if gain > best_gain:
                best_gain = gain
                best_feat = f_idx
                best_thr = float(thr)

    if best_feat == -1 or best_gain < 1e-6:
        return _TreeNode(is_leaf=True, value=mean_val)

    feature_importances[best_feat] += best_gain
    left_mask = X[:, best_feat] <= best_thr
    left_node = _fit_regression_tree(
        X[left_mask], residuals[left_mask], depth + 1, max_depth, min_samples_leaf, feature_importances
    )
    right_node = _fit_regression_tree(
        X[~left_mask], residuals[~left_mask], depth + 1, max_depth, min_samples_leaf, feature_importances
    )
    return _TreeNode(is_leaf=False, feature_idx=best_feat, threshold=best_thr, left=left_node, right=right_node)


class ConformalGBRT:
    """
    Residual Gradient Boosted Regression Trees in pure NumPy + Split Conformal Prediction.
    Produces point forecast (p50) and calibrated 80% prediction interval [p10, p90].
    """

    def __init__(
        self,
        n_estimators: int = 75,
        learning_rate: float = 0.06,
        max_depth: int = 2,
        min_samples_leaf: int = 16,
        alpha: float = 0.20,  # 1 - alpha = 80% coverage target
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.alpha = alpha

        self.init_pred: float = 0.0
        self.trees: List[_TreeNode] = []
        self.feature_names: List[str] = FEATURE_COLS.copy()
        self.feature_importances: np.ndarray = np.zeros(len(FEATURE_COLS))
        self.q_hat: float = 0.5
        self.scale_floor: float = 0.15

    def _prepare_X(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.feature_names].fillna(0.0).to_numpy(dtype=float)

    def _anchor(self, df: pd.DataFrame) -> np.ndarray:
        return df["prev_log_views_mean3"].fillna(df["prev_log_views_all"]).fillna(10.0).to_numpy(dtype=float)

    def fit(self, train_df: pd.DataFrame, cal_df: pd.DataFrame) -> "ConformalGBRT":
        X_train = self._prepare_X(train_df)
        anchor_train = self._anchor(train_df)
        y_resid = train_df["log_views"].to_numpy(dtype=float) - anchor_train

        self.init_pred = float(np.median(y_resid))
        preds = np.full_like(y_resid, self.init_pred, dtype=float)
        self.trees = []
        importances = np.zeros(X_train.shape[1], dtype=float)

        for _ in range(self.n_estimators):
            residuals = y_resid - preds
            tree = _fit_regression_tree(
                X_train, residuals, 0, self.max_depth, self.min_samples_leaf, importances
            )
            self.trees.append(tree)
            step = np.array([tree.predict_row(row) for row in X_train], dtype=float)
            preds += self.learning_rate * step

        total_imp = float(np.sum(importances))
        self.feature_importances = importances / total_imp if total_imp > 0 else importances

        # Split conformal calibration (heteroscedastic scaling by creator's own trailing std)
        cal_preds = self.predict_log(cal_df)
        y_cal = cal_df["log_views"].to_numpy(dtype=float)
        cal_scale = np.maximum(cal_df["prev_log_views_std5"].to_numpy(dtype=float), self.scale_floor)
        norm_scores = np.abs(y_cal - cal_preds) / cal_scale

        n_cal = len(norm_scores)
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - self.alpha)) / max(n_cal, 1))
        self.q_hat = float(np.quantile(norm_scores, q_level))
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        X = self._prepare_X(df)
        anchor = self._anchor(df)
        resid_pred = np.full(X.shape[0], self.init_pred, dtype=float)
        for tree in self.trees:
            resid_pred += self.learning_rate * np.array([tree.predict_row(row) for row in X], dtype=float)
        return anchor + resid_pred

    def predict_interval(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (p10_views, p50_views, p90_views) on original view scale."""
        log_p50 = self.predict_log(df)
        scale = np.maximum(df["prev_log_views_std5"].to_numpy(dtype=float), self.scale_floor)
        half_width = self.q_hat * scale
        p10 = np.expm1(np.maximum(0.0, log_p50 - half_width))
        p50 = np.expm1(np.maximum(0.0, log_p50))
        p90 = np.expm1(np.maximum(0.0, log_p50 + half_width))
        return p10, p50, p90

    def top_features(self, k: int = 8) -> List[Dict[str, float]]:
        pairs = sorted(
            zip(self.feature_names, self.feature_importances.tolist()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return [{"feature": f, "importance": round(val, 4)} for f, val in pairs[:k]]

    def save(self, path: str | Path) -> None:
        payload = {
            "mode": "residual_gbrt_over_mean3",
            "init_pred": self.init_pred,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "alpha": self.alpha,
            "q_hat": self.q_hat,
            "scale_floor": self.scale_floor,
            "feature_names": self.feature_names,
            "feature_importances": self.feature_importances.tolist(),
            "trees": [t.to_dict() for t in self.trees],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ConformalGBRT":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        m = cls(
            n_estimators=len(payload["trees"]),
            learning_rate=payload["learning_rate"],
            max_depth=payload["max_depth"],
            min_samples_leaf=payload["min_samples_leaf"],
            alpha=payload["alpha"],
        )
        m.init_pred = payload["init_pred"]
        m.q_hat = payload["q_hat"]
        m.scale_floor = payload["scale_floor"]
        m.feature_names = payload["feature_names"]
        m.feature_importances = np.array(payload["feature_importances"], dtype=float)
        m.trees = [_TreeNode.from_dict(t) for t in payload["trees"]]
        return m


def llm_heuristic_baseline_log(df: pd.DataFrame) -> np.ndarray:
    """
    Transparent proxy baseline mimicking a zero-shot LLM guessing from creator summary text
    (weights historical mean + static tutorial bump without learned interactions).
    Used for honest comparison when no live LLM API key is configured.
    """
    base = df["prev_log_views_all"].to_numpy(dtype=float)
    eng_bonus = np.where(df["prev_eng_rate_mean5"].to_numpy(dtype=float) > 0.05, 0.22, -0.05)
    tut_bonus = np.where(df["is_tutorial"].to_numpy(dtype=float) > 0.5, 0.28, 0.0)
    return base + eng_bonus + tut_bonus
