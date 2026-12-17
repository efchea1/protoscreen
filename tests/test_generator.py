from __future__ import annotations

import pandas as pd

from data.generate_synthetic_patients import CONDITIONS, generate_cohort


def test_seed_reproducible() -> None:
    a = generate_cohort(80, seed=42)
    b = generate_cohort(80, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_schema_and_bounds() -> None:
    df = generate_cohort(80, seed=42)
    assert list(df["patient_id"])[:2] == ["SYN-00001", "SYN-00002"]
    assert df["age"].between(18, 90).all()
    assert df["bmi"].between(16, 52).all()
    assert df["egfr"].between(12, 130).all()
    assert df["hba1c"].between(4.4, 13.5).all()
    assert set(df["sex"].unique()) <= {"Male", "Female"}
    assert set(df["race_ethnicity"].unique()) <= {"White", "Black", "Hispanic", "Asian", "Other"}
    for col in CONDITIONS:
        assert set(df[col].unique()) <= {0, 1}
    assert df.isna().sum().sum() == 0
    assert "SYNTHETIC" not in df.columns  # labels live in docs, not a leaked column
    assert set(df["split"].unique()) <= {"development", "holdout"}


def test_split_sizes_full_cohort() -> None:
    df = generate_cohort(3500, seed=42)
    assert (df["split"] == "development").sum() == 3000
    assert (df["split"] == "holdout").sum() == 500
    assert df.iloc[2999]["patient_id"] == "SYN-03000"
    assert df.iloc[3000]["patient_id"] == "SYN-03001"
