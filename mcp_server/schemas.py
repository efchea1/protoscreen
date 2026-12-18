"""Strict Pydantic schemas for ProtoScreen MCP tools.

Every tool returns structured data only. Free-text is limited to
citation snippets taken from the protocol.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Sex = Literal["Male", "Female"]
RaceEthnicity = Literal["White", "Black", "Hispanic", "Asian", "Other"]
CriterionKind = Literal["inclusion", "exclusion"]
PredicateOp = Literal["ge", "gt", "le", "lt", "eq", "ne", "between"]
Logic = Literal["all", "any"]
Decision = Literal["eligible", "ineligible"]
ScreenMode = Literal["precise", "template"]
SplitName = Literal["development", "holdout"]

CONDITION_FIELDS = (
    "obesity",
    "diabetes",
    "hypertension",
    "ckd",
    "prior_mi",
    "heart_failure",
    "copd",
    "prior_stroke",
)

NUMERIC_FIELDS = ("age", "bmi", "egfr", "hba1c")
PATIENT_FIELDS = ("patient_id", "age", "sex", "race_ethnicity", *NUMERIC_FIELDS[1:], *CONDITION_FIELDS)


class PatientProfile(BaseModel):
    """One fully synthetic patient. No real PHI."""

    patient_id: str = Field(..., pattern=r"^SYN-\d{5}$")
    age: int = Field(..., ge=18, le=90)
    sex: Sex
    race_ethnicity: RaceEthnicity
    bmi: float = Field(..., ge=16, le=52)
    obesity: int = Field(..., ge=0, le=1)
    diabetes: int = Field(..., ge=0, le=1)
    hypertension: int = Field(..., ge=0, le=1)
    ckd: int = Field(..., ge=0, le=1)
    prior_mi: int = Field(..., ge=0, le=1)
    heart_failure: int = Field(..., ge=0, le=1)
    copd: int = Field(..., ge=0, le=1)
    prior_stroke: int = Field(..., ge=0, le=1)
    egfr: float = Field(..., ge=12, le=130)
    hba1c: float = Field(..., ge=4.4, le=13.5)

    @field_validator(*CONDITION_FIELDS, mode="before")
    @classmethod
    def _binary(cls, value: object) -> int:
        return int(value)


class Predicate(BaseModel):
    """A single comparison against a patient field."""

    field: str
    op: PredicateOp
    value: float | str | None = None
    value_max: float | None = None


class Criterion(BaseModel):
    id: str
    kind: CriterionKind
    logic: Logic = "all"
    predicates: list[Predicate]
    citation: str
    risk_flag: str | None = None


class EligibilityCriteria(BaseModel):
    protocol_id: str
    title: str | None = None
    inclusion: list[Criterion]
    exclusion: list[Criterion]
    risk_flags: list[str] = Field(default_factory=list)
    extractor: str = "rule_based"
    notes: list[str] = Field(default_factory=list)


class CriterionEvaluation(BaseModel):
    criterion_id: str
    kind: CriterionKind
    passed: bool
    citation: str
    detail: str


class ScreeningResult(BaseModel):
    patient_id: str
    protocol_id: str
    mode: ScreenMode
    decision: Decision
    eligible: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    p_eligible: float = Field(..., ge=0.0, le=1.0)
    reasoning: list[str]
    citations: list[str]
    evaluations: list[CriterionEvaluation]
    failed_criteria: list[str]


class ExtractRequest(BaseModel):
    protocol_text: str = Field(..., min_length=20)
    protocol_id: str | None = None


class ScreenRequest(BaseModel):
    patient: PatientProfile
    criteria: EligibilityCriteria
    mode: ScreenMode = "precise"


class EvaluateRequest(BaseModel):
    protocol_id: str = Field(..., description="hf-sglt2, ckd-sglt2, or t2d-sglt2")
    mode: ScreenMode = "precise"
    split: SplitName = "holdout"
    max_patients: int | None = Field(default=None, ge=1)
