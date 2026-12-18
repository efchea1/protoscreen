"""Isotonic calibration is fit on development scores only."""

from __future__ import annotations

import inspect

import numpy as np

from evaluation.calibration import expected_calibration_error
from evaluation.recalibrate import (
    apply_isotonic,
    calibrate_setting,
    collect_scores,
    fit_isotonic,
)
from mcp_server.paths import GOLD_CSV


def test_isotonic_reduces_ece_on_overconfident_scores() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    p = np.full(10, 0.9)
    p_hold = np.full(8, 0.9)
    y_hold = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    model = fit_isotonic(p, y)
    calibrated = apply_isotonic(model, p_hold)
    assert expected_calibration_error(y_hold, calibrated) < expected_calibration_error(y_hold, p_hold)
    assert np.all(np.diff(apply_isotonic(model, np.array([0.1, 0.5, 0.9]))) >= -1e-9)


def test_calibrate_setting_fits_development_and_leaves_gold(monkeypatch) -> None:
    gold_before = GOLD_CSV.read_bytes()
    result = calibrate_setting(
        "ckd-sglt2",
        "precise",
        extractor="rule_based",
        max_patients_dev=80,
        max_patients_holdout=40,
    )
    assert result["fit_split"] == "development"
    assert result["eval_split"] == "holdout"
    assert result["gold_relabeled"] is False
    assert result["n_development"] == 80
    assert result["n_holdout"] == 40
    assert result["holdout"]["ece_calibrated"] <= result["holdout"]["ece_raw"]
    assert GOLD_CSV.read_bytes() == gold_before


def test_collect_scores_development_does_not_need_gold_csv(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("development scoring must not read the hold-out gold CSV")

    monkeypatch.setattr("evaluation.recalibrate.load_gold", boom)
    payload = collect_scores(
        "hf-sglt2",
        "precise",
        "development",
        max_patients=12,
    )
    assert payload["split"] == "development"
    assert payload["n"] == 12
    assert payload["p_raw"].shape == (12,)


def test_source_fits_on_development_only() -> None:
    from evaluation import recalibrate

    source = inspect.getsource(recalibrate)
    assert 'FIT_SPLIT = "development"' in source
    assert "to_csv" not in source
