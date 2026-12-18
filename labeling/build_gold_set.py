"""Build the 500-patient hold-out gold set from the synthetic cohort."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from labeling.gold_rules import add_gold_labels  # noqa: E402
from mcp_server.paths import GOLD_CSV, PATIENTS_CSV  # noqa: E402


def main() -> None:
    if not PATIENTS_CSV.exists():
        raise SystemExit(f"Missing {PATIENTS_CSV}. Run data/generate_synthetic_patients.py first.")

    df = pd.read_csv(PATIENTS_CSV)
    labeled = add_gold_labels(df)
    holdout = labeled[labeled["split"] == "holdout"].copy()
    if len(holdout) != 500:
        raise SystemExit(f"Expected 500 hold-out rows, found {len(holdout)}")

    GOLD_CSV.parent.mkdir(parents=True, exist_ok=True)
    if GOLD_CSV.exists():
        print(
            f"{GOLD_CSV} already exists. Refusing to overwrite frozen "
            "hf/ckd hold-out labels. T2D gold is computed on the fly."
        )
    else:
        holdout.to_csv(GOLD_CSV, index=False, encoding="utf-8")
        print(f"Wrote {len(holdout)} gold-labelled hold-out patients to {GOLD_CSV}")

    print("ALL PATIENT DATA ARE SYNTHETIC. No real PHI is used.")
    print("\nHF protocol eligibility rate:", round(holdout["gold_eligible_hf"].mean(), 3))
    print("CKD protocol eligibility rate:", round(holdout["gold_eligible_ckd"].mean(), 3))
    print("T2D protocol eligibility rate:", round(holdout["gold_eligible_t2d"].mean(), 3))
    print("\nHF ineligible reasons (top):")
    print(holdout.loc[holdout["gold_eligible_hf"] == 0, "gold_reason_hf"].value_counts().head(8).to_string())
    print("\nCKD ineligible reasons (top):")
    print(holdout.loc[holdout["gold_eligible_ckd"] == 0, "gold_reason_ckd"].value_counts().head(8).to_string())
    print("\nT2D ineligible reasons (top):")
    print(holdout.loc[holdout["gold_eligible_t2d"] == 0, "gold_reason_t2d"].value_counts().head(8).to_string())


if __name__ == "__main__":
    main()
