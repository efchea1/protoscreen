"""Repository paths. All file IO is UTF-8."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
PROTOCOLS_DIR = REPO_ROOT / "protocols"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

PATIENTS_CSV = DATA_DIR / "protoscreen_synthetic_patients.csv"
GOLD_CSV = DATA_DIR / "evaluation_gold_set.csv"

PROTOCOL_FILES = {
    "hf-sglt2": PROTOCOLS_DIR / "heart_failure_sglt2.txt",
    "ckd-sglt2": PROTOCOLS_DIR / "ckd_sglt2.txt",
    "t2d-sglt2": PROTOCOLS_DIR / "type2_diabetes_sglt2.txt",
}

GOLD_ELIGIBLE_COLUMN = {
    "hf-sglt2": "gold_eligible_hf",
    "ckd-sglt2": "gold_eligible_ckd",
    "t2d-sglt2": "gold_eligible_t2d",
}

GOLD_REASON_COLUMN = {
    "hf-sglt2": "gold_reason_hf",
    "ckd-sglt2": "gold_reason_ckd",
    "t2d-sglt2": "gold_reason_t2d",
}

TUNING_DIR = REPORTS_DIR / "tuning"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_protocol_text(protocol_id: str) -> str:
    try:
        path = PROTOCOL_FILES[protocol_id]
    except KeyError as exc:
        known = ", ".join(sorted(PROTOCOL_FILES))
        raise ValueError(f"Unknown protocol_id {protocol_id!r}. Known: {known}") from exc
    return read_text(path)
