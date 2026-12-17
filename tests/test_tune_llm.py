from __future__ import annotations

import inspect

import pytest

from data.generate_synthetic_patients import generate_cohort
from evaluation import tune_llm
from evaluation.tune_llm import HoldoutGuardError, assert_development_only, run_tuning
from labeling.gold_rules import add_gold_labels
from mcp_server.paths import load_protocol_text

HF_TEXT = load_protocol_text("hf-sglt2")

HF_PAYLOAD = {
    "protocol_id": "hf-sglt2",
    "title": "A Phase 3 randomised trial of an SGLT2 inhibitor in adults with heart failure.",
    "inclusion": [
        {
            "id": "i1",
            "kind": "inclusion",
            "logic": "all",
            "predicates": [
                {"field": "age", "op": "ge", "value": 18, "value_max": None},
                {"field": "age", "op": "le", "value": 85, "value_max": None},
            ],
            "citation": "Male or female, age 18 to 85 years at screening.",
            "risk_flag": "age",
        },
        {
            "id": "i2",
            "kind": "inclusion",
            "logic": "all",
            "predicates": [{"field": "heart_failure", "op": "eq", "value": 1, "value_max": None}],
            "citation": "Documented heart failure.",
            "risk_flag": "heart_failure",
        },
        {
            "id": "i3",
            "kind": "inclusion",
            "logic": "all",
            "predicates": [{"field": "egfr", "op": "ge", "value": 30, "value_max": None}],
            "citation": "Estimated glomerular filtration rate (eGFR) greater than or equal to 30 mL/min/1.73 m2.",
            "risk_flag": "kidney",
        },
    ],
    "exclusion": [
        {
            "id": "e1",
            "kind": "exclusion",
            "logic": "all",
            "predicates": [{"field": "egfr", "op": "lt", "value": 30, "value_max": None}],
            "citation": "eGFR less than 30 mL/min/1.73 m2.",
            "risk_flag": "kidney",
        },
        {
            "id": "e2",
            "kind": "exclusion",
            "logic": "all",
            "predicates": [{"field": "bmi", "op": "ge", "value": 40, "value_max": None}],
            "citation": "Body mass index (BMI) greater than or equal to 40 kg/m2.",
            "risk_flag": "weight",
        },
        {
            "id": "e3",
            "kind": "exclusion",
            "logic": "all",
            "predicates": [{"field": "hba1c", "op": "gt", "value": 10.5, "value_max": None}],
            "citation": "Poorly controlled diabetes, defined as HbA1c greater than 10.5%.",
            "risk_flag": "diabetes",
        },
        {
            "id": "e4",
            "kind": "exclusion",
            "logic": "all",
            "predicates": [{"field": "prior_stroke", "op": "eq", "value": 1, "value_max": None}],
            "citation": "History of prior stroke.",
            "risk_flag": "stroke",
        },
        {
            "id": "e5",
            "kind": "exclusion",
            "logic": "all",
            "predicates": [{"field": "copd", "op": "eq", "value": 1, "value_max": None}],
            "citation": "Chronic obstructive pulmonary disease (COPD).",
            "risk_flag": "copd",
        },
    ],
    "risk_flags": [],
    "notes": [],
}


class MockLLMClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.n_calls = 0

    def complete_json(self, *, system: str, user: str, output_type: type) -> dict:
        self.n_calls += 1
        assert "INCLUSION CRITERIA" in user
        return self.payload


def _development_frame(n: int = 25):
    df = generate_cohort(80, seed=42)
    return add_gold_labels(df[df["split"] == "development"].head(n).reset_index(drop=True))


def test_hf_citations_are_spans() -> None:
    for item in HF_PAYLOAD["inclusion"] + HF_PAYLOAD["exclusion"]:
        assert item["citation"] in HF_TEXT


def test_tune_llm_on_development_sample_with_mock() -> None:
    client = MockLLMClient(HF_PAYLOAD)
    patients = _development_frame(20)
    report = run_tuning(
        "hf-sglt2",
        n=20,
        seed=42,
        client=client,
        patients=patients,
        write=False,
    )
    assert report["split"] == "development"
    assert report["n"] == 20
    assert report["overall"]["accuracy"] == 1.0
    assert report["overall"]["fnr"] == 0.0
    assert report["error_patterns"]["n_fn"] == 0
    assert client.n_calls == 1
    assert report["extractor"] == "llm"
    assert "Not a hold-out score" in report["disclaimer"]


def test_refuses_holdout_rows() -> None:
    df = add_gold_labels(generate_cohort(80, seed=42))
    holdout = df[df["split"] == "holdout"].head(5)
    with pytest.raises(HoldoutGuardError, match="development-only"):
        assert_development_only(holdout)
    with pytest.raises(HoldoutGuardError):
        run_tuning("hf-sglt2", client=MockLLMClient(HF_PAYLOAD), patients=holdout, write=False)


def test_source_does_not_load_holdout_gold() -> None:
    source = inspect.getsource(tune_llm)
    assert "load_gold" not in source
    assert "GOLD_CSV" not in source


def test_never_opens_holdout_gold_csv(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("hold-out gold CSV must not be read during tuning")

    monkeypatch.setattr("mcp_server.cohort.load_gold", boom)
    monkeypatch.setattr("evaluation.tune_llm.load_patients", boom)
    patients = _development_frame(8)
    report = run_tuning(
        "hf-sglt2",
        client=MockLLMClient(HF_PAYLOAD),
        patients=patients,
        write=False,
    )
    assert report["n"] == 8
