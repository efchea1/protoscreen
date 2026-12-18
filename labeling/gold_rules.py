"""Independent gold-standard rules for the evaluation protocols.

These functions are the label source. They are written from the protocol
intent, not by calling the extractor. Disagreement between this module
and extract+screen is a pipeline error.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# Heart-failure SGLT2-style protocol (PROTO-HF-001 / hf-sglt2)
HF_AGE_MIN = 18
HF_AGE_MAX = 85
HF_EGFR_MIN = 30
HF_BMI_MAX = 40  # exclusion is BMI >= 40, so eligible if BMI < 40
HF_HBA1C_MAX = 10.5  # exclusion is HbA1c > 10.5, so eligible if HbA1c <= 10.5

# CKD SGLT2-style protocol (PROTO-CKD-001 / ckd-sglt2)
CKD_AGE_MIN = 18
CKD_AGE_MAX = 85  # exclusion: age > 85
CKD_EGFR_MIN = 20
CKD_EGFR_MAX = 90
CKD_EGFR_OR_DIABETES = 45  # diabetes OR eGFR < 45
CKD_BMI_MIN = 18.5

# Type-2-diabetes SGLT2-style protocol (PROTO-T2D-001 / t2d-sglt2)
T2D_AGE_MIN = 18
T2D_AGE_MAX = 85
T2D_HBA1C_MIN = 6.5
T2D_HBA1C_MAX = 10.5
T2D_EGFR_MIN = 45
T2D_BMI_MAX = 40  # exclusion is BMI >= 40, so eligible if BMI < 40


def gold_eligible_hf(row: Any) -> bool:
    return (
        HF_AGE_MIN <= int(row["age"]) <= HF_AGE_MAX
        and int(row["heart_failure"]) == 1
        and float(row["egfr"]) >= HF_EGFR_MIN
        and float(row["bmi"]) < HF_BMI_MAX
        and float(row["hba1c"]) <= HF_HBA1C_MAX
        and int(row["prior_stroke"]) == 0
        and int(row["copd"]) == 0
    )


def gold_reason_hf(row: Any) -> str:
    reasons = []
    if not (HF_AGE_MIN <= int(row["age"]) <= HF_AGE_MAX):
        reasons.append("age")
    if int(row["heart_failure"]) != 1:
        reasons.append("no_heart_failure")
    if float(row["egfr"]) < HF_EGFR_MIN:
        reasons.append("egfr")
    if float(row["bmi"]) >= HF_BMI_MAX:
        reasons.append("bmi")
    if float(row["hba1c"]) > HF_HBA1C_MAX:
        reasons.append("hba1c")
    if int(row["prior_stroke"]) == 1:
        reasons.append("prior_stroke")
    if int(row["copd"]) == 1:
        reasons.append("copd")
    return ",".join(reasons) if reasons else "eligible"


def gold_eligible_ckd(row: Any) -> bool:
    egfr = float(row["egfr"])
    diabetes_or_lower_egfr = int(row["diabetes"]) == 1 or egfr < CKD_EGFR_OR_DIABETES
    return (
        CKD_AGE_MIN <= int(row["age"]) <= CKD_AGE_MAX
        and CKD_EGFR_MIN <= egfr <= CKD_EGFR_MAX
        and diabetes_or_lower_egfr
        and int(row["heart_failure"]) == 0
        and int(row["prior_mi"]) == 0
        and float(row["bmi"]) >= CKD_BMI_MIN
    )


def gold_reason_ckd(row: Any) -> str:
    reasons = []
    egfr = float(row["egfr"])
    if not (CKD_AGE_MIN <= int(row["age"]) <= CKD_AGE_MAX):
        reasons.append("age")
    if not (CKD_EGFR_MIN <= egfr <= CKD_EGFR_MAX):
        reasons.append("egfr_range")
    if not (int(row["diabetes"]) == 1 or egfr < CKD_EGFR_OR_DIABETES):
        reasons.append("no_diabetes_and_egfr_ge_45")
    if int(row["heart_failure"]) == 1:
        reasons.append("heart_failure")
    if int(row["prior_mi"]) == 1:
        reasons.append("prior_mi")
    if float(row["bmi"]) < CKD_BMI_MIN:
        reasons.append("bmi")
    return ",".join(reasons) if reasons else "eligible"


def gold_eligible_t2d(row: Any) -> bool:
    return (
        T2D_AGE_MIN <= int(row["age"]) <= T2D_AGE_MAX
        and int(row["diabetes"]) == 1
        and T2D_HBA1C_MIN <= float(row["hba1c"]) <= T2D_HBA1C_MAX
        and float(row["egfr"]) >= T2D_EGFR_MIN
        and float(row["bmi"]) < T2D_BMI_MAX
        and int(row["heart_failure"]) == 0
        and int(row["prior_stroke"]) == 0
    )


def gold_reason_t2d(row: Any) -> str:
    reasons = []
    if not (T2D_AGE_MIN <= int(row["age"]) <= T2D_AGE_MAX):
        reasons.append("age")
    if int(row["diabetes"]) != 1:
        reasons.append("no_diabetes")
    if not (T2D_HBA1C_MIN <= float(row["hba1c"]) <= T2D_HBA1C_MAX):
        reasons.append("hba1c_range")
    if float(row["egfr"]) < T2D_EGFR_MIN:
        reasons.append("egfr")
    if float(row["bmi"]) >= T2D_BMI_MAX:
        reasons.append("bmi")
    if int(row["heart_failure"]) == 1:
        reasons.append("heart_failure")
    if int(row["prior_stroke"]) == 1:
        reasons.append("prior_stroke")
    return ",".join(reasons) if reasons else "eligible"


def add_gold_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["gold_eligible_hf"] = out.apply(gold_eligible_hf, axis=1).astype(int)
    out["gold_reason_hf"] = out.apply(gold_reason_hf, axis=1)
    out["gold_eligible_ckd"] = out.apply(gold_eligible_ckd, axis=1).astype(int)
    out["gold_reason_ckd"] = out.apply(gold_reason_ckd, axis=1)
    out["gold_eligible_t2d"] = out.apply(gold_eligible_t2d, axis=1).astype(int)
    out["gold_reason_t2d"] = out.apply(gold_reason_t2d, axis=1)
    return out
