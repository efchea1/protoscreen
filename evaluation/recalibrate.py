"""Fit a probability calibrator on development scores; apply on hold-out.

Isotonic regression maps the screener's raw `p_eligible` (fixed confidence
schedule) to empirical gold rates. Fit uses the development split only.
Hold-out labels are used solely to *report* ECE after the mapping is
applied. Gold CSVs are never written. Eligibility decisions are not changed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression

from evaluation.calibration import calibration_report, expected_calibration_error
from labeling.gold_rules import add_gold_labels
from mcp_server.cohort import iter_profiles, load_gold, load_patients
from mcp_server.paths import GOLD_ELIGIBLE_COLUMN, PROTOCOL_FILES
from mcp_server.schemas import EligibilityCriteria
from mcp_server.tools import extract_protocol, screen_one

FIT_SPLIT = "development"
EVAL_SPLIT = "holdout"


def fit_isotonic(p_raw: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    """Monotone map raw p_eligible → P(gold eligible). Clip out-of-range inputs."""
    p_raw = np.clip(np.asarray(p_raw, dtype=float), 0.0, 1.0)
    y = np.asarray(y, dtype=float)
    if len(p_raw) == 0:
        raise ValueError("Cannot fit isotonic regression on an empty sample")
    model = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    model.fit(p_raw, y)
    return model


def apply_isotonic(model: IsotonicRegression, p_raw: np.ndarray) -> np.ndarray:
    p_raw = np.clip(np.asarray(p_raw, dtype=float), 0.0, 1.0)
    calibrated = np.clip(model.predict(p_raw), 0.0, 1.0)
    return np.round(calibrated.astype(float), 4)


def unique_mapping(model: IsotonicRegression, p_raw: np.ndarray) -> dict[str, float]:
    uniq = np.unique(np.clip(np.asarray(p_raw, dtype=float), 0.0, 1.0))
    mapped = apply_isotonic(model, uniq)
    return {f"{float(src):.4f}": float(dst) for src, dst in zip(uniq, mapped)}


def collect_scores(
    protocol_id: str,
    mode: str,
    split: str,
    *,
    extractor: str = "rule_based",
    criteria: EligibilityCriteria | None = None,
    max_patients: int | None = None,
) -> dict[str, Any]:
    """Screen a split and return gold labels plus raw p_eligible.

    Development gold is computed on the fly. Hold-out gold is read from the
    frozen CSV and never rewritten.
    """
    if protocol_id not in PROTOCOL_FILES:
        known = ", ".join(sorted(PROTOCOL_FILES))
        raise ValueError(f"Unknown protocol_id {protocol_id!r}. Known: {known}")
    gold_col = GOLD_ELIGIBLE_COLUMN[protocol_id]
    if split == "holdout":
        frame = load_gold()
    elif split == "development":
        frame = add_gold_labels(load_patients(split="development"))
    else:
        raise ValueError("split must be 'development' or 'holdout'")
    if max_patients is not None:
        frame = frame.head(max_patients).copy()
    if criteria is None:
        criteria = extract_protocol(protocol_id, extractor=extractor)
    results = [screen_one(patient, criteria, mode=mode) for patient in iter_profiles(frame)]
    y_true = frame[gold_col].to_numpy(dtype=int)
    y_pred = np.array([int(r.eligible) for r in results], dtype=int)
    p_raw = np.array([r.p_eligible for r in results], dtype=float)
    return {
        "protocol_id": protocol_id,
        "mode": mode,
        "split": split,
        "extractor": criteria.extractor,
        "n": int(len(frame)),
        "y_true": y_true,
        "y_pred": y_pred,
        "p_raw": p_raw,
        "criteria": criteria,
    }


def calibrate_setting(
    protocol_id: str,
    mode: str,
    *,
    extractor: str = "rule_based",
    criteria: EligibilityCriteria | None = None,
    max_patients_dev: int | None = None,
    max_patients_holdout: int | None = None,
) -> dict[str, Any]:
    """Fit isotonic on development; evaluate raw vs calibrated ECE on hold-out."""
    if criteria is None:
        criteria = extract_protocol(protocol_id, extractor=extractor)
    dev = collect_scores(
        protocol_id,
        mode,
        FIT_SPLIT,
        extractor=extractor,
        criteria=criteria,
        max_patients=max_patients_dev,
    )
    hold = collect_scores(
        protocol_id,
        mode,
        EVAL_SPLIT,
        extractor=extractor,
        criteria=criteria,
        max_patients=max_patients_holdout,
    )
    model = fit_isotonic(dev["p_raw"], dev["y_true"])
    p_dev_cal = apply_isotonic(model, dev["p_raw"])
    p_hold_cal = apply_isotonic(model, hold["p_raw"])
    raw_hold = calibration_report(hold["y_true"], hold["p_raw"])
    cal_hold = calibration_report(hold["y_true"], p_hold_cal)
    cal_dev = calibration_report(dev["y_true"], p_dev_cal)
    return {
        "disclaimer": "ALL PATIENT DATA ARE SYNTHETIC. Not for clinical use.",
        "method": "isotonic",
        "fit_split": FIT_SPLIT,
        "eval_split": EVAL_SPLIT,
        "protocol_id": protocol_id,
        "mode": mode,
        "extractor": criteria.extractor,
        "gold_relabeled": False,
        "decisions_unchanged": True,
        "n_development": dev["n"],
        "n_holdout": hold["n"],
        "mapping": unique_mapping(model, np.concatenate([dev["p_raw"], hold["p_raw"]])),
        "development": {
            "ece_raw": expected_calibration_error(dev["y_true"], dev["p_raw"]),
            "ece_calibrated": cal_dev["ece"],
            "brier_calibrated": cal_dev["brier"],
        },
        "holdout": {
            "ece_raw": raw_hold["ece"],
            "ece_calibrated": cal_hold["ece"],
            "brier_raw": raw_hold["brier"],
            "brier_calibrated": cal_hold["brier"],
            "reliability_raw": raw_hold["reliability"],
            "reliability_calibrated": cal_hold["reliability"],
            "n_true_eligible": int(hold["y_true"].sum()),
        },
        "y_true_holdout": hold["y_true"],
        "p_raw_holdout": hold["p_raw"],
        "p_cal_holdout": p_hold_cal,
        "y_pred_holdout": hold["y_pred"],
    }
