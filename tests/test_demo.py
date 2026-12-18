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


def test_patient_search_finds_exact_and_partial_development_ids() -> None:
    ids = [f"SYN-{i:05d}" for i in range(1, 12)] + ["SYN-03000", "SYN-03001", "SYN-03500"]
    assert demo_app.filter_development_patient_ids(ids, "SYN-00007") == ["SYN-00007"]
    assert demo_app.filter_development_patient_ids(ids, "syn-00007") == ["SYN-00007"]
    assert demo_app.filter_development_patient_ids(ids, "00007") == ["SYN-00007"]
    assert demo_app.filter_development_patient_ids(ids, "SYN00007") == ["SYN-00007"]
    prefix = demo_app.filter_development_patient_ids(ids, "SYN-000")
    assert "SYN-00007" in prefix
    assert prefix == [pid for pid in ids if pid.startswith("SYN-000") and pid <= "SYN-03000"]
    assert "SYN-03001" not in prefix
    assert demo_app.filter_development_patient_ids(ids, "SYN-03001") == []
    all_dev = demo_app.filter_development_patient_ids(ids, "")
    assert "SYN-03000" in all_dev
    assert "SYN-03001" not in all_dev
    assert "SYN-03500" not in all_dev


def test_development_tuning_table_not_holdout() -> None:
    assert all(row["split"] == "development" for row in demo_app.DEV_TUNING)
    assert all(row["n"] == 100 for row in demo_app.DEV_TUNING)
    assert all(row["accuracy"] == 1.0 for row in demo_app.DEV_TUNING)
    assert all(row["fnr"] == 0.0 for row in demo_app.DEV_TUNING)


def test_export_payload_json_and_csv() -> None:
    frame = demo_app.load_demo_cohort()
    row = frame.iloc[0]
    patient = demo_app.row_to_patient(row)
    result, _criteria = demo_app.screen_with_extractor(patient, "ckd-sglt2", "rule_based")
    gold_eligible, gold_reason = demo_app.gold_for_row(row, "ckd-sglt2")
    payload = demo_app.build_export_payload(
        patient_id=str(row["patient_id"]),
        protocol_id="ckd-sglt2",
        mode="precise",
        gold_eligible=gold_eligible,
        gold_reason=gold_reason,
        results=[("rule_based", result)],
    )
    assert payload["split"] == "development"
    assert payload["disclaimer"] == demo_app.DISCLAIMER
    assert payload["results"][0]["extractor"] == "rule_based"
    assert payload["results"][0]["decision"] == result.decision
    json_text = demo_app.export_payload_json(payload)
    assert '"split": "development"' in json_text
    assert "hold-out" not in json_text.lower().replace("hold out", "hold-out")
    csv_text = demo_app.export_payload_csv(payload)
    assert "patient_id,protocol_id,mode" in csv_text.replace(" ", "") or "patient_id" in csv_text
    assert str(row["patient_id"]) in csv_text
    assert demo_app.export_filename(payload, "json").endswith(".json")
    assert demo_app.export_filename(payload, "csv").endswith(".csv")
    assert "holdout" not in demo_app.export_filename(payload, "json")
