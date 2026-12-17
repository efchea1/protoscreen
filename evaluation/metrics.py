"""Overall classification metrics and Wilson 95% confidence intervals."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return None, None
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n) / denom
    return round(centre - margin, 4), round(centre + margin, 4)


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def false_negative_rate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """FNR = FN / (TP + FN): truly eligible, predicted ineligible (wrongly shut out)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    positives = int(np.sum(y_true == 1))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    rate = fn / positives if positives else None
    lo, hi = wilson_interval(fn, positives) if positives else (None, None)
    return {
        "n_true_eligible": positives,
        "false_negatives": fn,
        "fnr": None if rate is None else round(rate, 4),
        "fnr_ci95": [lo, hi],
    }


def overall_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    counts = confusion(y_true, y_pred)
    zero = dict(zero_division=0)
    return {
        "n": int(len(y_true)),
        **counts,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, **zero)), 4),
        "recall": round(float(recall_score(y_true, y_pred, **zero)), 4),
        "f1": round(float(f1_score(y_true, y_pred, **zero)), 4),
        **false_negative_rate(y_true, y_pred),
        "prevalence": round(float(np.mean(y_true)), 4) if len(y_true) else None,
    }
