"""Precise extract+screen must recover the independent gold rules."""

from __future__ import annotations

from data.generate_synthetic_patients import generate_cohort
from labeling.gold_rules import add_gold_labels
from mcp_server.cohort import _profile
from mcp_server.extractor import extract_protocol
from mcp_server.screener import screen_patient as screen_one


def test_precise_matches_gold_on_both_protocols() -> None:
    df = add_gold_labels(generate_cohort(400, seed=42))
    hf = extract_protocol("hf-sglt2")
    ckd = extract_protocol("ckd-sglt2")
    t2d = extract_protocol("t2d-sglt2")
    for _, row in df.iterrows():
        patient = _profile(row)
        hf_hat = screen_one(patient, hf, mode="precise")
        ckd_hat = screen_one(patient, ckd, mode="precise")
        t2d_hat = screen_one(patient, t2d, mode="precise")
        assert int(hf_hat.eligible) == int(row["gold_eligible_hf"]), (
            patient.patient_id,
            row["gold_reason_hf"],
            hf_hat.failed_criteria,
        )
        assert int(ckd_hat.eligible) == int(row["gold_eligible_ckd"]), (
            patient.patient_id,
            row["gold_reason_ckd"],
            ckd_hat.failed_criteria,
        )
        assert int(t2d_hat.eligible) == int(row["gold_eligible_t2d"]), (
            patient.patient_id,
            row["gold_reason_t2d"],
            t2d_hat.failed_criteria,
        )
