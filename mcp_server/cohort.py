"""Load synthetic patients as schema-validated profiles."""

from __future__ import annotations

import pandas as pd

from mcp_server.paths import GOLD_CSV, PATIENTS_CSV
from mcp_server.schemas import PATIENT_FIELDS, PatientProfile, SplitName


def _profile(row: pd.Series) -> PatientProfile:
    payload = {field: row[field] for field in PATIENT_FIELDS}
    return PatientProfile.model_validate(payload)


def load_patients(split: SplitName | None = None, path=None) -> pd.DataFrame:
    csv_path = path or PATIENTS_CSV
    df = pd.read_csv(csv_path)
    if split is not None:
        df = df[df["split"] == split].copy()
    return df.reset_index(drop=True)


def load_gold() -> pd.DataFrame:
    return pd.read_csv(GOLD_CSV)


def iter_profiles(df: pd.DataFrame) -> list[PatientProfile]:
    return [_profile(row) for _, row in df.iterrows()]
