from __future__ import annotations

from mcp_server.extractor import extract_protocol
from mcp_server.schemas import PatientProfile
from mcp_server.screener import screen_patient


def _patient(**overrides) -> PatientProfile:
    base = dict(
        patient_id="SYN-00001",
        age=62,
        sex="Female",
        race_ethnicity="White",
        bmi=28.0,
        obesity=0,
        diabetes=1,
        hypertension=1,
        ckd=0,
        prior_mi=0,
        heart_failure=1,
        copd=0,
        prior_stroke=0,
        egfr=55.0,
        hba1c=7.2,
    )
    base.update(overrides)
    return PatientProfile.model_validate(base)


def test_hf_eligible_precise() -> None:
    criteria = extract_protocol("hf-sglt2")
    result = screen_patient(_patient(), criteria, mode="precise")
    assert result.eligible is True
    assert result.decision == "eligible"
    assert result.citations


def test_hf_excluded_by_egfr() -> None:
    criteria = extract_protocol("hf-sglt2")
    result = screen_patient(_patient(egfr=22.0, ckd=1), criteria, mode="precise")
    assert result.eligible is False
    assert result.failed_criteria


def test_template_excludes_ckd_flag_despite_adequate_egfr() -> None:
    criteria = extract_protocol("hf-sglt2")
    patient = _patient(egfr=48.0, ckd=1)
    precise = screen_patient(patient, criteria, mode="precise")
    template = screen_patient(patient, criteria, mode="template")
    assert precise.eligible is True
    assert template.eligible is False


def test_t2d_template_excludes_ckd_flag_despite_adequate_egfr() -> None:
    criteria = extract_protocol("t2d-sglt2")
    patient = _patient(
        diabetes=1,
        hba1c=7.4,
        egfr=60.0,
        ckd=1,
        heart_failure=0,
        prior_stroke=0,
        bmi=28.0,
        obesity=0,
    )
    precise = screen_patient(patient, criteria, mode="precise")
    template = screen_patient(patient, criteria, mode="template")
    assert precise.eligible is True
    assert template.eligible is False


def test_template_excludes_any_diabetes_not_just_high_hba1c() -> None:
    criteria = extract_protocol("hf-sglt2")
    patient = _patient(diabetes=1, hba1c=7.0)
    precise = screen_patient(patient, criteria, mode="precise")
    template = screen_patient(patient, criteria, mode="template")
    assert precise.eligible is True
    assert template.eligible is False
