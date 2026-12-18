from __future__ import annotations

from mcp_server.extractor import extract_eligibility, extract_protocol
from mcp_server.paths import load_protocol_text


def _fields(criteria, kind: str) -> set[str]:
    block = criteria.inclusion if kind == "inclusion" else criteria.exclusion
    return {pred.field for crit in block for pred in crit.predicates}


def test_hf_protocol_extracts_expected_fields() -> None:
    criteria = extract_protocol("hf-sglt2")
    assert criteria.extractor == "rule_based"
    assert "age" in _fields(criteria, "inclusion")
    assert "heart_failure" in _fields(criteria, "inclusion")
    assert "egfr" in _fields(criteria, "inclusion")
    assert "bmi" in _fields(criteria, "exclusion")
    assert "hba1c" in _fields(criteria, "exclusion")
    assert "prior_stroke" in _fields(criteria, "exclusion")
    assert "copd" in _fields(criteria, "exclusion")
    assert "kidney" in criteria.risk_flags
    assert all(c.citation for c in criteria.inclusion + criteria.exclusion)


def test_ckd_protocol_or_logic() -> None:
    criteria = extract_protocol("ckd-sglt2")
    any_of = [c for c in criteria.inclusion if c.logic == "any"]
    assert any_of, "diabetes OR eGFR < 45 should be any-of"
    fields = {p.field for p in any_of[0].predicates}
    assert fields == {"diabetes", "egfr"}
    assert "heart_failure" in _fields(criteria, "exclusion")
    assert "prior_mi" in _fields(criteria, "exclusion")


def test_egfr_not_confused_with_egfr_gene() -> None:
    text = """
STUDY: TOY
INCLUSION CRITERIA
1. EGFR mutation-positive non-small cell lung cancer.
EXCLUSION CRITERIA
1. Prior EGFR tyrosine kinase inhibitor.
"""
    criteria = extract_eligibility(text, protocol_id="toy")
    assert _fields(criteria, "inclusion") == set()
    assert _fields(criteria, "exclusion") == set()


def test_egfr_phrase_and_inequality_symbol() -> None:
    text = """
INCLUSION CRITERIA
1. Estimated glomerular filtration rate ≥ 30 mL/min/1.73 m2.
EXCLUSION CRITERIA
1. BMI >= 40 kg/m2.
"""
    criteria = extract_eligibility(text, protocol_id="toy")
    inc = [p for c in criteria.inclusion for p in c.predicates]
    assert inc[0].field == "egfr"
    assert inc[0].op == "ge"
    assert inc[0].value == 30
    exc = [p for c in criteria.exclusion for p in c.predicates]
    assert exc[0].field == "bmi"
    assert exc[0].op == "ge"


def test_t2d_protocol_extracts_hba1c_range() -> None:
    criteria = extract_protocol("t2d-sglt2")
    assert "diabetes" in _fields(criteria, "inclusion")
    assert "hba1c" in _fields(criteria, "inclusion")
    assert "egfr" in _fields(criteria, "inclusion")
    assert "bmi" in _fields(criteria, "exclusion")
    assert "heart_failure" in _fields(criteria, "exclusion")
    hba1c = [
        p
        for c in criteria.inclusion
        for p in c.predicates
        if p.field == "hba1c"
    ]
    assert hba1c
    assert hba1c[0].op == "between"
    assert hba1c[0].value == 6.5
    assert hba1c[0].value_max == 10.5


def test_load_protocol_utf8() -> None:
    text = load_protocol_text("hf-sglt2")
    assert "eGFR" in text
    assert "INCLUSION CRITERIA" in text
