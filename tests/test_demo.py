"""Smoke tests for the Streamlit demo helpers.

The UI is not launched here. Helpers must stay on the development split
and must not read or score the hold-out gold set.
"""

from __future__ import annotations

import inspect

from mcp_server.paths import GOLD_CSV
from mcp_server.schemas import PatientProfile

from demo import app as demo_app


def test_disclaimer_matches_requirement() -> None:
    assert demo_app.DISCLAIMER == "All patient data is synthetic. Not for clinical use."


def test_source_does_not_touch_holdout() -> None:
    source = inspect.getsource(demo_app)
    assert "load_gold" not in source
    assert "evaluate_batch" not in source
    assert "GOLD_CSV" not in source


def test_demo_cohort_is_development_only() -> None:
    frame = demo_app.load_demo_cohort()
    assert (frame["split"] == "development").all()
    numbers = frame["patient_id"].map(lambda pid: int(str(pid).split("-")[1]))
    assert int(numbers.min()) >= 1
    assert int(numbers.max()) <= 3000
    assert "SYN-03001" not in set(frame["patient_id"])


def test_rule_based_screen_smoke() -> None:
    frame = demo_app.load_demo_cohort()
    row = frame.iloc[0]
    patient = demo_app.row_to_patient(row)
    assert isinstance(patient, PatientProfile)
    result, criteria = demo_app.screen_with_extractor(patient, "ckd-sglt2", "rule_based")
    assert result.decision in {"eligible", "ineligible"}
    assert 0.0 <= result.confidence <= 1.0
    assert criteria.extractor == "rule_based"
    assert result.citations


def test_gold_for_row_does_not_read_csv(monkeypatch) -> None:
    row = demo_app.load_demo_cohort().iloc[0]

    def boom(*_args, **_kwargs):
        raise AssertionError(f"unexpected read of {GOLD_CSV}")

    monkeypatch.setattr("pandas.read_csv", boom)
    eligible, reason = demo_app.gold_for_row(row, "hf-sglt2")
    assert isinstance(eligible, bool)
    assert isinstance(reason, str)


def test_development_tuning_table_not_holdout() -> None:
    assert all(row["split"] == "development" for row in demo_app.DEV_TUNING)
    assert all(row["n"] == 100 for row in demo_app.DEV_TUNING)
    assert all(row["accuracy"] == 1.0 for row in demo_app.DEV_TUNING)
    assert all(row["fnr"] == 0.0 for row in demo_app.DEV_TUNING)
