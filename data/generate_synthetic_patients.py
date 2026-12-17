"""
ProtoScreen synthetic patient cohort generator
==============================================

Generates a fully synthetic patient dataset (n=3500) for evaluation of
protocol eligibility screening, equity analysis, and calibration.

Conditions modeled (8):
1. Obesity (explicit flag, also reflected in BMI)
2. Diabetes
3. Hypertension
4. Chronic kidney disease (CKD)
5. Prior myocardial infarction
6. Heart failure
7. COPD
8. Prior stroke

No real patient data is used. All parameters are approximations from
publicly available sources. Fixed seed for full reproducibility.

The generation logic is the EquityLens cohort specification supplied with
this project (seed = 42). ProtoScreen adds a documented development /
hold-out split and writes UTF-8 CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_PATIENTS = 3500
N_DEVELOPMENT = 3000
N_HOLDOUT = 500
RANDOM_SEED = 42
OUTPUT_FILE = Path(__file__).resolve().parent / "protoscreen_synthetic_patients.csv"

CONDITIONS = [
    "obesity",
    "diabetes",
    "hypertension",
    "ckd",
    "prior_mi",
    "heart_failure",
    "copd",
    "prior_stroke",
]


def generate_cohort(n_patients: int = N_PATIENTS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Return a synthetic cohort. Uses the global NumPy RNG to match seed=42."""
    if n_patients < 1:
        raise ValueError("n_patients must be at least 1")

    np.random.seed(seed)

    age = np.random.normal(loc=58, scale=12, size=n_patients)
    age = np.clip(age, 18, 90).astype(int)

    sex = np.random.choice(["Male", "Female"], size=n_patients, p=[0.48, 0.52])

    race_ethnicity = np.random.choice(
        ["White", "Black", "Hispanic", "Asian", "Other"],
        size=n_patients,
        p=[0.60, 0.13, 0.19, 0.06, 0.02],
    )

    bmi_base = np.random.normal(loc=28.5, scale=5.2, size=n_patients)
    bmi = bmi_base + (age - 50) * 0.04
    bmi = np.clip(bmi, 16, 52)
    bmi = np.round(bmi, 1)
    obesity = (bmi >= 30).astype(int)

    logit_diabetes = -3.2 + 0.035 * (age - 40) + 0.08 * (bmi - 25)
    prob_diabetes = 1 / (1 + np.exp(-logit_diabetes))
    diabetes = np.random.binomial(1, prob_diabetes)

    logit_htn = -2.4 + 0.045 * (age - 40) + 0.06 * (bmi - 25)
    prob_htn = 1 / (1 + np.exp(-logit_htn))
    hypertension = np.random.binomial(1, prob_htn)

    logit_ckd = -4.1 + 0.055 * (age - 40) + 1.1 * diabetes
    prob_ckd = 1 / (1 + np.exp(-logit_ckd))
    ckd = np.random.binomial(1, prob_ckd)

    logit_mi = -4.8 + 0.06 * (age - 40) + 0.7 * diabetes + 0.5 * hypertension
    prob_mi = 1 / (1 + np.exp(-logit_mi))
    prior_mi = np.random.binomial(1, prob_mi)

    logit_hf = -4.5 + 0.05 * (age - 40) + 1.4 * prior_mi + 0.6 * diabetes + 0.4 * hypertension
    prob_hf = 1 / (1 + np.exp(-logit_hf))
    heart_failure = np.random.binomial(1, prob_hf)

    logit_copd = -4.3 + 0.065 * (age - 40)
    prob_copd = 1 / (1 + np.exp(-logit_copd))
    copd = np.random.binomial(1, prob_copd)

    logit_stroke = -5.2 + 0.07 * (age - 40) + 0.8 * hypertension + 0.5 * diabetes + 0.6 * prior_mi
    prob_stroke = 1 / (1 + np.exp(-logit_stroke))
    prior_stroke = np.random.binomial(1, prob_stroke)

    egfr_base = np.random.normal(loc=85, scale=18, size=n_patients)
    egfr = egfr_base - (age - 40) * 0.45 - ckd * 25
    egfr = np.clip(egfr, 12, 130)
    egfr = np.round(egfr, 1)

    # Both branches are drawn so the RNG stream matches the original script.
    hba1c = np.where(
        diabetes == 1,
        np.random.normal(loc=7.9, scale=1.3, size=n_patients),
        np.random.normal(loc=5.5, scale=0.35, size=n_patients),
    )
    hba1c = np.clip(hba1c, 4.4, 13.5)
    hba1c = np.round(hba1c, 1)

    split = np.where(np.arange(n_patients) < min(N_DEVELOPMENT, n_patients), "development", "holdout")
    if n_patients != N_PATIENTS:
        # For tests: last ~14% hold-out, matching 500/3500.
        n_hold = max(1, int(round(n_patients * N_HOLDOUT / N_PATIENTS)))
        split = np.array(["development"] * (n_patients - n_hold) + ["holdout"] * n_hold)

    return pd.DataFrame(
        {
            "patient_id": [f"SYN-{i:05d}" for i in range(1, n_patients + 1)],
            "age": age,
            "sex": sex,
            "race_ethnicity": race_ethnicity,
            "bmi": bmi,
            "obesity": obesity,
            "diabetes": diabetes,
            "hypertension": hypertension,
            "ckd": ckd,
            "prior_mi": prior_mi,
            "heart_failure": heart_failure,
            "copd": copd,
            "prior_stroke": prior_stroke,
            "egfr": egfr,
            "hba1c": hba1c,
            "split": split,
        }
    )


def print_summary(df: pd.DataFrame, seed: int) -> None:
    print("=" * 60)
    print(f"ProtoScreen synthetic cohort — n = {len(df)}")
    print(f"Random seed: {seed}")
    print("ALL PATIENT DATA ARE SYNTHETIC. No real PHI is used.")
    print("=" * 60)

    print("\nSplit:")
    print(df["split"].value_counts().to_string())

    print("\nAge summary:")
    print(df["age"].describe().round(1).to_string())

    print("\nSex distribution:")
    print(df["sex"].value_counts(normalize=True).round(3).to_string())

    print("\nRace/ethnicity distribution:")
    print(df["race_ethnicity"].value_counts(normalize=True).round(3).to_string())

    print("\nCondition prevalence:")
    print(df[CONDITIONS].mean().round(3).to_string())

    print("\nLab summaries:")
    print(df[["bmi", "egfr", "hba1c"]].describe().round(1).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the ProtoScreen synthetic cohort.")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Regenerate in memory and check it matches the committed CSV.",
    )
    parser.add_argument("--out", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()

    df = generate_cohort(N_PATIENTS, RANDOM_SEED)
    print_summary(df, RANDOM_SEED)

    if args.check_only:
        if not args.out.exists():
            raise SystemExit(f"Missing committed CSV: {args.out}")
        committed = pd.read_csv(args.out)
        # Split column must match; dtypes can differ (int vs int64).
        pd.testing.assert_frame_equal(
            df.reset_index(drop=True),
            committed.reset_index(drop=True),
            check_dtype=False,
        )
        print(f"\nReproducibility check passed against {args.out}")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"\nSaved to: {args.out}")
    print("Generation complete.")


if __name__ == "__main__":
    main()
