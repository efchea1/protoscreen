from __future__ import annotations

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)

from evaluation.calibration import calibration_report, expected_calibration_error, reliability_table
from evaluation.metrics import overall_metrics, wilson_interval
from evaluation.subgroup_analysis import equity_gap


def test_overall_metrics_known_counts() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 1])
    m = overall_metrics(y_true, y_pred)
    assert m["tp"] == 2
    assert m["fn"] == 1
    assert m["tn"] == 2
    assert m["fp"] == 1
    assert m["fnr"] == round(1 / 3, 4)


def test_wilson_interval_bounds() -> None:
    lo, hi = wilson_interval(10, 30)
    assert lo is not None and hi is not None
    assert 0 <= lo <= 10 / 30 <= hi <= 1


def test_ece_perfectly_calibrated() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p, n_bins=2) == 0.0


def test_ece_overconfident() -> None:
    y = np.array([0, 0, 0, 1])
    p = np.array([0.9, 0.9, 0.9, 0.9])
    assert expected_calibration_error(y, p, n_bins=2) > 0.4


def test_reliability_empty_bins() -> None:
    table = reliability_table(np.array([1, 0]), np.array([0.1, 0.2]), n_bins=5)
    assert table[0]["n"] == 1  # 0.1 falls in [0.0, 0.2)
    assert table[1]["n"] == 1  # 0.2 falls in [0.2, 0.4)
    assert table[-1]["n"] == 0


def test_sklearn_classification_metrics_match() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 1])
    m = overall_metrics(y_true, y_pred)
    zero = dict(zero_division=0)
    assert m["accuracy"] == round(float(accuracy_score(y_true, y_pred)), 4)
    assert m["precision"] == round(float(precision_score(y_true, y_pred, **zero)), 4)
    assert m["recall"] == round(float(recall_score(y_true, y_pred, **zero)), 4)
    assert m["f1"] == round(float(f1_score(y_true, y_pred, **zero)), 4)


def test_sklearn_brier_score_match() -> None:
    y_true = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])
    report = calibration_report(y_true, p)
    assert report["brier"] == round(float(brier_score_loss(y_true, p)), 4)


def test_equity_gap_skips_tiny_groups() -> None:
    rows = [
        {"group": "A", "fnr": 0.4, "n_true_eligible": 50},
        {"group": "B", "fnr": 0.1, "n_true_eligible": 50},
        {"group": "C", "fnr": 1.0, "n_true_eligible": 2},
    ]
    gap = equity_gap(rows, min_n=20)
    assert gap["gap"] == 0.3
    assert gap["max_group"] == "A"
