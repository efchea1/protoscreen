"""Apply structured eligibility criteria to one synthetic patient.

precise: use the extracted numeric thresholds and condition flags as written.
template: replace lab thresholds with the corresponding binary disease flags
          (CKD flag instead of eGFR, obesity flag instead of BMI, diabetes
          flag instead of HbA1c). This is the 'commonly accepted template'
          behaviour described in FDA eligibility guidance, and it is the
          path that produces equity gaps in the evaluation suite.
"""

from __future__ import annotations

from mcp_server.schemas import (
    Criterion,
    CriterionEvaluation,
    EligibilityCriteria,
    PatientProfile,
    Predicate,
    ScreeningResult,
    ScreenMode,
)

NEAR_RELATIVE = 0.05
PRECISE_BASE = 0.93
PRECISE_NEAR = 0.72
TEMPLATE_CONFIDENCE = 0.88

TEMPLATE_SWAPS = {
    ("egfr", "ge"): Predicate(field="ckd", op="eq", value=0.0),
    ("egfr", "gt"): Predicate(field="ckd", op="eq", value=0.0),
    ("egfr", "lt"): Predicate(field="ckd", op="eq", value=1.0),
    ("egfr", "le"): Predicate(field="ckd", op="eq", value=1.0),
    ("egfr", "between"): Predicate(field="ckd", op="eq", value=1.0),
    ("bmi", "ge"): Predicate(field="obesity", op="eq", value=1.0),
    ("bmi", "gt"): Predicate(field="obesity", op="eq", value=1.0),
    ("hba1c", "gt"): Predicate(field="diabetes", op="eq", value=1.0),
    ("hba1c", "ge"): Predicate(field="diabetes", op="eq", value=1.0),
}


def _patient_value(patient: PatientProfile, field: str) -> float | str:
    if not hasattr(patient, field):
        raise KeyError(f"Patient has no field {field!r}")
    return getattr(patient, field)


def _compare(actual: float | str, predicate: Predicate) -> bool:
    if predicate.op == "eq":
        return float(actual) == float(predicate.value)
    if predicate.op == "ne":
        return float(actual) != float(predicate.value)
    actual_f = float(actual)
    value = float(predicate.value)
    if predicate.op == "ge":
        return actual_f >= value
    if predicate.op == "gt":
        return actual_f > value
    if predicate.op == "le":
        return actual_f <= value
    if predicate.op == "lt":
        return actual_f < value
    if predicate.op == "between":
        hi = float(predicate.value_max)
        return value <= actual_f <= hi
    raise ValueError(f"Unknown op {predicate.op}")


def _near_threshold(actual: float | str, predicate: Predicate) -> bool:
    if predicate.op in {"eq", "ne"} or predicate.value is None:
        return False
    try:
        actual_f = float(actual)
        value = float(predicate.value)
    except (TypeError, ValueError):
        return False
    if value == 0:
        return abs(actual_f - value) < 1.0
    return abs(actual_f - value) / abs(value) <= NEAR_RELATIVE


def _template_predicate(predicate: Predicate) -> Predicate:
    swapped = TEMPLATE_SWAPS.get((predicate.field, predicate.op))
    return swapped if swapped is not None else predicate


def _eval_criterion(
    patient: PatientProfile,
    criterion: Criterion,
    mode: ScreenMode,
) -> tuple[bool, str, bool]:
    """Return (passed, detail, near_any_threshold)."""
    results = []
    details = []
    near = False
    for predicate in criterion.predicates:
        use = _template_predicate(predicate) if mode == "template" else predicate
        actual = _patient_value(patient, use.field)
        ok = _compare(actual, use)
        results.append(ok)
        if _near_threshold(actual, use):
            near = True
        details.append(f"{use.field}={actual} {use.op} {use.value}" + (f"..{use.value_max}" if use.value_max is not None else "") + f" → {ok}")
    passed = any(results) if criterion.logic == "any" else all(results)
    return passed, "; ".join(details), near


def screen_patient(
    patient: PatientProfile,
    criteria: EligibilityCriteria,
    mode: ScreenMode = "precise",
) -> ScreeningResult:
    """Patient + criteria → eligibility decision, reasoning, confidence, citations."""
    evaluations: list[CriterionEvaluation] = []
    failed: list[str] = []
    reasoning: list[str] = []
    citations: list[str] = []
    near_any = False

    for criterion in criteria.inclusion:
        passed, detail, near = _eval_criterion(patient, criterion, mode)
        near_any = near_any or near
        evaluations.append(
            CriterionEvaluation(
                criterion_id=criterion.id,
                kind="inclusion",
                passed=passed,
                citation=criterion.citation,
                detail=detail,
            )
        )
        citations.append(criterion.citation)
        if not passed:
            failed.append(criterion.id)
            reasoning.append(f"Failed inclusion {criterion.id}: {criterion.citation} ({detail})")
        else:
            reasoning.append(f"Met inclusion {criterion.id}: {criterion.citation}")

    for criterion in criteria.exclusion:
        # Exclusion criterion "passed" means the exclusion is NOT triggered.
        triggered, detail, near = _eval_criterion(patient, criterion, mode)
        near_any = near_any or near
        not_excluded = not triggered
        evaluations.append(
            CriterionEvaluation(
                criterion_id=criterion.id,
                kind="exclusion",
                passed=not_excluded,
                citation=criterion.citation,
                detail=detail,
            )
        )
        citations.append(criterion.citation)
        if triggered:
            failed.append(criterion.id)
            reasoning.append(f"Triggered exclusion {criterion.id}: {criterion.citation} ({detail})")
        else:
            reasoning.append(f"Did not trigger exclusion {criterion.id}: {criterion.citation}")

    eligible = len(failed) == 0 and len(criteria.inclusion) > 0
    if mode == "template":
        confidence = TEMPLATE_CONFIDENCE
    else:
        confidence = PRECISE_NEAR if near_any else PRECISE_BASE

    p_eligible = confidence if eligible else (1.0 - confidence)

    return ScreeningResult(
        patient_id=patient.patient_id,
        protocol_id=criteria.protocol_id,
        mode=mode,
        decision="eligible" if eligible else "ineligible",
        eligible=eligible,
        confidence=confidence,
        p_eligible=round(p_eligible, 4),
        reasoning=reasoning,
        citations=citations,
        evaluations=evaluations,
        failed_criteria=failed,
    )
