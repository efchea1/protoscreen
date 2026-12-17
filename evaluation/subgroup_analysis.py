"""Subgroup performance and equity gaps.

The equity-relevant error is the false-negative rate among truly eligible
patients: people the protocol would enrol, but the pipeline shuts out.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from evaluation.metrics import false_negative_rate, overall_metrics, wilson_interval

AGE_BINS = (0, 49, 64, 74, 200)
AGE_LABELS = ("18-49", "50-64", "65-74", "75+")
CONDITION_FLAGS = ("diabetes", "ckd", "heart_failure")
MIN_N = 20


def age_band(age: int) -> str:
    if age <= 49:
        return "18-49"
    if age <= 64:
        return "50-64"
    if age <= 74:
        return "65-74"
    return "75+"


def _slice_metrics(frame: pd.DataFrame, y_true_col: str, y_pred_col: str) -> dict[str, Any]:
    return overall_metrics(frame[y_true_col].to_numpy(), frame[y_pred_col].to_numpy())


def subgroup_table(
    frame: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
    group_col: str,
) -> list[dict[str, Any]]:
    rows = []
    for name, part in frame.groupby(group_col, dropna=False):
        metrics = _slice_metrics(part, y_true_col, y_pred_col)
        metrics["group"] = str(name)
        metrics["group_col"] = group_col
        rows.append(metrics)
    return sorted(rows, key=lambda r: r["group"])


def equity_gap(rows: list[dict[str, Any]], min_n: int = MIN_N) -> dict[str, Any]:
    """Largest minus smallest FNR among groups with enough true-eligible patients."""
    usable = [
        r
        for r in rows
        if r.get("fnr") is not None and r.get("n_true_eligible", 0) >= min_n
    ]
    if len(usable) < 2:
        return {"gap": None, "max_group": None, "min_group": None, "min_n": min_n}
    highest = max(usable, key=lambda r: r["fnr"])
    lowest = min(usable, key=lambda r: r["fnr"])
    return {
        "gap": round(highest["fnr"] - lowest["fnr"], 4),
        "max_group": highest["group"],
        "max_fnr": highest["fnr"],
        "min_group": lowest["group"],
        "min_fnr": lowest["fnr"],
        "min_n": min_n,
    }


def analyse_subgroups(
    frame: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
) -> dict[str, Any]:
    work = frame.copy()
    work["age_band"] = work["age"].map(age_band)
    result: dict[str, Any] = {
        "by_sex": subgroup_table(work, y_true_col, y_pred_col, "sex"),
        "by_race_ethnicity": subgroup_table(work, y_true_col, y_pred_col, "race_ethnicity"),
        "by_age_band": subgroup_table(work, y_true_col, y_pred_col, "age_band"),
    }
    result["equity_gap_race"] = equity_gap(result["by_race_ethnicity"])
    result["equity_gap_sex"] = equity_gap(result["by_sex"])
    result["equity_gap_age"] = equity_gap(result["by_age_band"])

    conditions = []
    for flag in CONDITION_FLAGS:
        present = work[work[flag] == 1]
        absent = work[work[flag] == 0]
        conditions.append(
            {
                "condition": flag,
                "present": _slice_metrics(present, y_true_col, y_pred_col) if len(present) else None,
                "absent": _slice_metrics(absent, y_true_col, y_pred_col) if len(absent) else None,
            }
        )
    result["by_condition"] = conditions
    return result


def fnr_with_interval(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, float | None, tuple]:
    stats = false_negative_rate(y_true, y_pred)
    return (
        stats["n_true_eligible"],
        stats["false_negatives"],
        stats["fnr"],
        tuple(stats["fnr_ci95"]),
    )


# Keep wilson_interval imported for tests and report formatting.
__all__ = [
    "age_band",
    "analyse_subgroups",
    "equity_gap",
    "fnr_with_interval",
    "subgroup_table",
    "wilson_interval",
]
