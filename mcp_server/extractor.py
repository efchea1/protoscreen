"""Rule-based eligibility extractor.

Parses protocol inclusion/exclusion text into structured criteria with
citations. This is the offline default so the MCP server runs without an
API key. An LLM path can replace or sit beside this later.

Known care: eGFR (kidney test) is matched separately from EGFR (a gene).
A case-insensitive 'egfr' token would treat 'EGFR mutation' as kidney
function. See tests/test_extractor.py.
"""

from __future__ import annotations

import re

from mcp_server.paths import load_protocol_text
from mcp_server.schemas import Criterion, EligibilityCriteria, Predicate

_SECTION_INCLUSION = re.compile(r"inclusion\s+criteria", re.IGNORECASE)
_SECTION_EXCLUSION = re.compile(r"exclusion\s+criteria", re.IGNORECASE)
_STUDY_ID = re.compile(r"STUDY:\s*(\S+)")
_TITLE = re.compile(r"Title:\s*(.+)")

# Kidney lab: case-sensitive abbreviation, case-insensitive full phrase.
_EGFR_ABBREV = re.compile(r"(?<![A-Za-z])eGFR(?![A-Za-z])")
_EGFR_PHRASE = re.compile(r"estimated glomerular filtration rate", re.IGNORECASE)

_AGE_RANGE = re.compile(
    r"age\s+(\d+)\s*(?:to|-|–)\s*(\d+)\s*years",
    re.IGNORECASE,
)
_AGE_OR_OLDER = re.compile(r"age\s+(\d+)\s*years\s+or\s+older", re.IGNORECASE)
_AGE_GREATER = re.compile(
    r"age\s+(?:greater than|>)\s*(\d+)\s*years",
    re.IGNORECASE,
)

_NUM = r"(\d+(?:\.\d+)?)"
_GE = r"(?:greater than or equal to|≥|>=)"
_GT = r"(?:greater than|>)"
_LE = r"(?:less than or equal to|≤|<=)"
_LT = r"(?:less than|<)"


def _mentions_egfr(text: str) -> bool:
    return bool(_EGFR_ABBREV.search(text) or _EGFR_PHRASE.search(text))


def _split_sections(protocol_text: str) -> tuple[str | None, str | None, list[str], list[str]]:
    protocol_id = None
    title = None
    match = _STUDY_ID.search(protocol_text)
    if match:
        protocol_id = match.group(1).strip()
    match = _TITLE.search(protocol_text)
    if title_match := match:
        title = title_match.group(1).strip()

    lines = protocol_text.splitlines()
    section = None
    inclusion: list[str] = []
    exclusion: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if _SECTION_INCLUSION.search(line):
            section = "inclusion"
            continue
        if _SECTION_EXCLUSION.search(line):
            section = "exclusion"
            continue
        if section == "inclusion":
            inclusion.append(line)
        elif section == "exclusion":
            exclusion.append(line)
    return protocol_id, title, inclusion, exclusion


def _item_text(line: str) -> str:
    return re.sub(r"^\d+\.\s*", "", line).strip()


def _age_predicates(text: str) -> list[Predicate]:
    found: list[Predicate] = []
    if match := _AGE_RANGE.search(text):
        found.append(Predicate(field="age", op="ge", value=float(match.group(1))))
        found.append(Predicate(field="age", op="le", value=float(match.group(2))))
        return found
    if match := _AGE_OR_OLDER.search(text):
        found.append(Predicate(field="age", op="ge", value=float(match.group(1))))
    if match := _AGE_GREATER.search(text):
        found.append(Predicate(field="age", op="gt", value=float(match.group(1))))
    return found


def _egfr_predicates(text: str) -> list[Predicate]:
    if not _mentions_egfr(text):
        return []
    found: list[Predicate] = []
    between = re.search(rf"between\s+{_NUM}\s+and\s+{_NUM}", text, re.IGNORECASE)
    if between:
        lo, hi = float(between.group(1)), float(between.group(2))
        found.append(Predicate(field="egfr", op="between", value=min(lo, hi), value_max=max(lo, hi)))
        return found
    if match := re.search(rf"{_GE}\s*{_NUM}", text, re.IGNORECASE):
        found.append(Predicate(field="egfr", op="ge", value=float(match.group(1))))
    if match := re.search(rf"{_GT}\s*{_NUM}", text, re.IGNORECASE):
        # Avoid double-matching "greater than or equal" as "greater than".
        if "or equal" not in text.lower() and "≥" not in text and ">=" not in text:
            found.append(Predicate(field="egfr", op="gt", value=float(match.group(1))))
    if match := re.search(rf"{_LT}\s*{_NUM}", text, re.IGNORECASE):
        if "or equal" not in text.lower():
            found.append(Predicate(field="egfr", op="lt", value=float(match.group(1))))
    if match := re.search(rf"{_LE}\s*{_NUM}", text, re.IGNORECASE):
        found.append(Predicate(field="egfr", op="le", value=float(match.group(1))))
    return found


def _bmi_predicates(text: str) -> list[Predicate]:
    if not re.search(r"\bBMI\b|body mass index", text, re.IGNORECASE):
        return []
    if match := re.search(rf"{_GE}\s*{_NUM}", text, re.IGNORECASE):
        return [Predicate(field="bmi", op="ge", value=float(match.group(1)))]
    if match := re.search(rf"{_LT}\s*{_NUM}", text, re.IGNORECASE):
        return [Predicate(field="bmi", op="lt", value=float(match.group(1)))]
    if match := re.search(rf"{_GT}\s*{_NUM}", text, re.IGNORECASE):
        if "or equal" not in text.lower():
            return [Predicate(field="bmi", op="gt", value=float(match.group(1)))]
    return []


def _hba1c_predicates(text: str) -> list[Predicate]:
    if not re.search(r"hba1c", text, re.IGNORECASE):
        return []
    between = re.search(rf"between\s+{_NUM}\s+and\s+{_NUM}", text, re.IGNORECASE)
    if between:
        lo, hi = float(between.group(1)), float(between.group(2))
        return [
            Predicate(
                field="hba1c",
                op="between",
                value=min(lo, hi),
                value_max=max(lo, hi),
            )
        ]
    if match := re.search(rf"{_GT}\s*{_NUM}", text, re.IGNORECASE):
        if "or equal" not in text.lower():
            return [Predicate(field="hba1c", op="gt", value=float(match.group(1)))]
    if match := re.search(rf"{_GE}\s*{_NUM}", text, re.IGNORECASE):
        return [Predicate(field="hba1c", op="ge", value=float(match.group(1)))]
    if match := re.search(rf"{_LE}\s*{_NUM}", text, re.IGNORECASE):
        return [Predicate(field="hba1c", op="le", value=float(match.group(1)))]
    if match := re.search(rf"{_LT}\s*{_NUM}", text, re.IGNORECASE):
        if "or equal" not in text.lower():
            return [Predicate(field="hba1c", op="lt", value=float(match.group(1)))]
    return []


def _condition_eq(text: str) -> list[Predicate]:
    lowered = text.lower()
    found: list[Predicate] = []
    mapping = [
        (r"heart failure", "heart_failure"),
        (r"prior stroke|history of prior stroke", "prior_stroke"),
        (r"chronic obstructive pulmonary disease|\bcopd\b", "copd"),
        (r"prior myocardial infarction|prior mi\b", "prior_mi"),
        (r"chronic kidney disease|\bckd\b", "ckd"),
        (r"type 2 diabetes|diabetes mellitus|\bdiabetes\b", "diabetes"),
    ]
    for pattern, field in mapping:
        if re.search(pattern, lowered):
            found.append(Predicate(field=field, op="eq", value=1.0))
    return found


def _risk_flag(predicates: list[Predicate]) -> str | None:
    fields = {p.field for p in predicates}
    if "egfr" in fields or "ckd" in fields:
        return "kidney"
    if "age" in fields:
        return "age"
    if "bmi" in fields or "obesity" in fields:
        return "weight"
    if "hba1c" in fields or "diabetes" in fields:
        return "diabetes"
    if "heart_failure" in fields:
        return "heart_failure"
    if "prior_stroke" in fields:
        return "stroke"
    if "copd" in fields:
        return "copd"
    if "prior_mi" in fields:
        return "prior_mi"
    return None


def _parse_line(line: str, kind: str, index: int) -> Criterion | None:
    text = _item_text(line)
    if not text or text.lower().startswith("these eligibility"):
        return None
    if text.lower().startswith("title:"):
        return None

    or_split = bool(re.search(r"\sOR\s", text))
    predicates: list[Predicate] = []
    predicates.extend(_age_predicates(text))
    predicates.extend(_egfr_predicates(text))
    predicates.extend(_bmi_predicates(text))
    predicates.extend(_hba1c_predicates(text))

    # Condition flags: skip diabetes if this line is only an HbA1c rule.
    condition_preds = _condition_eq(text)
    if any(p.field == "hba1c" for p in predicates):
        condition_preds = [p for p in condition_preds if p.field != "diabetes"]
    # When a line gives an eGFR range, that range is the operational
    # definition of kidney disease; do not also require the binary CKD flag.
    if any(p.field == "egfr" for p in predicates):
        condition_preds = [p for p in condition_preds if p.field != "ckd"]
    predicates.extend(condition_preds)

    if not predicates:
        return None

    logic = "any" if or_split and len(predicates) > 1 else "all"
    # "diabetes OR eGFR < 45": age/BMI-style ANDs are not in that line.
    if or_split:
        predicates = [p for p in predicates if p.field in {"diabetes", "egfr"}] or predicates
        logic = "any" if len(predicates) > 1 else "all"

    cid = f"{kind[0]}{index}"
    return Criterion(
        id=cid,
        kind=kind,  # type: ignore[arg-type]
        logic=logic,  # type: ignore[arg-type]
        predicates=predicates,
        citation=text,
        risk_flag=_risk_flag(predicates),
    )


def extract_eligibility(protocol_text: str, protocol_id: str | None = None) -> EligibilityCriteria:
    """Protocol text → structured inclusion/exclusion criteria + risk flags."""
    parsed_id, title, inclusion_lines, exclusion_lines = _split_sections(protocol_text)
    resolved_id = protocol_id or parsed_id or "unknown"

    inclusion: list[Criterion] = []
    for i, line in enumerate(inclusion_lines, start=1):
        criterion = _parse_line(line, "inclusion", i)
        if criterion:
            inclusion.append(criterion)

    exclusion: list[Criterion] = []
    for i, line in enumerate(exclusion_lines, start=1):
        criterion = _parse_line(line, "exclusion", i)
        if criterion:
            exclusion.append(criterion)

    flags = []
    for criterion in inclusion + exclusion:
        if criterion.risk_flag and criterion.risk_flag not in flags:
            flags.append(criterion.risk_flag)

    notes = []
    if not inclusion:
        notes.append("No inclusion criteria were parsed.")
    if not exclusion:
        notes.append("No exclusion criteria were parsed.")

    return EligibilityCriteria(
        protocol_id=resolved_id,
        title=title,
        inclusion=inclusion,
        exclusion=exclusion,
        risk_flags=flags,
        extractor="rule_based",
        notes=notes,
    )


def extract_protocol(protocol_id: str) -> EligibilityCriteria:
    """Load a bundled protocol file and extract structured criteria."""
    return extract_eligibility(load_protocol_text(protocol_id), protocol_id=protocol_id)
