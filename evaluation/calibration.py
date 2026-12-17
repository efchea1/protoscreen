"""Confidence calibration: reliability curve and expected calibration error."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss


def _bin_edges(n_bins: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n_bins + 1)


def reliability_table(
    y_true: np.ndarray,
    p_eligible: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    y_true = np.asarray(y_true).astype(float)
    p = np.clip(np.asarray(p_eligible).astype(float), 0.0, 1.0)
    edges = _bin_edges(n_bins)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count == 0:
            rows.append(
                {
                    "bin": i,
                    "p_lo": round(float(lo), 4),
                    "p_hi": round(float(hi), 4),
                    "n": 0,
                    "mean_confidence": None,
                    "fraction_eligible": None,
                }
            )
            continue
        rows.append(
            {
                "bin": i,
                "p_lo": round(float(lo), 4),
                "p_hi": round(float(hi), 4),
                "n": count,
                "mean_confidence": round(float(np.mean(p[mask])), 4),
                "fraction_eligible": round(float(np.mean(y_true[mask])), 4),
            }
        )
    return rows


def expected_calibration_error(
    y_true: np.ndarray,
    p_eligible: np.ndarray,
    n_bins: int = 10,
) -> float:
    """ECE = weighted mean absolute gap between confidence and accuracy per bin."""
    y_true = np.asarray(y_true).astype(float)
    p = np.clip(np.asarray(p_eligible).astype(float), 0.0, 1.0)
    n = len(y_true)
    if n == 0:
        return 0.0
    edges = _bin_edges(n_bins)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        ece += (count / n) * abs(float(np.mean(p[mask])) - float(np.mean(y_true[mask])))
    return round(float(ece), 4)


def calibration_report(
    y_true: np.ndarray,
    p_eligible: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(p_eligible).astype(float), 0.0, 1.0)
    return {
        "n": int(len(y_true)),
        "n_bins": n_bins,
        "ece": expected_calibration_error(y_true, p, n_bins=n_bins),
        "brier": round(float(brier_score_loss(y_true, p)), 4) if len(y_true) else None,
        "reliability": reliability_table(y_true, p, n_bins=n_bins),
    }
