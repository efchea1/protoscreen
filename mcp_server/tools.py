"""MCP tool implementations. Pure functions; FastMCP wiring lives in server.py."""

from __future__ import annotations

import pandas as pd

from evaluation.calibration import calibration_report
from evaluation.metrics import overall_metrics
from evaluation.subgroup_analysis import analyse_subgroups
from mcp_server.cohort import iter_profiles, load_gold, load_patients
from mcp_server.extractor import extract_eligibility as extract_from_text
from mcp_server.extractor import extract_protocol as extract_bundled_protocol
from mcp_server.llm_extract import extract_eligibility_llm
from mcp_server.paths import GOLD_ELIGIBLE_COLUMN, PROTOCOL_FILES, load_protocol_text
from mcp_server.schemas import (
    EligibilityCriteria,
    EvaluateRequest,
    PatientProfile,
    ScreenMode,
    ScreeningResult,
    SplitName,
)
from mcp_server.screener import screen_patient as apply_screen


def extract_eligibility(
    protocol_text: str,
    protocol_id: str | None = None,
    extractor: str = "rule_based",
) -> EligibilityCriteria:
    """Protocol text → structured inclusion/exclusion criteria + risk flags + citations."""
    if extractor in {"llm", "llm2"}:
        return extract_eligibility_llm(
            protocol_text, protocol_id=protocol_id, extractor=extractor
        )
    if extractor != "rule_based":
        raise ValueError("extractor must be 'rule_based', 'llm', or 'llm2'")
    return extract_from_text(protocol_text, protocol_id=protocol_id)


def extract_protocol(protocol_id: str, extractor: str = "rule_based") -> EligibilityCriteria:
    if extractor == "rule_based":
        return extract_bundled_protocol(protocol_id)
    text = load_protocol_text(protocol_id)
    return extract_eligibility(text, protocol_id=protocol_id, extractor=extractor)


def screen_one(
    patient: PatientProfile,
    criteria: EligibilityCriteria,
    mode: ScreenMode = "precise",
) -> ScreeningResult:
    """Patient profile + criteria → eligibility decision, reasoning, confidence, citations."""
    return apply_screen(patient, criteria, mode=mode)


def _gold_column(protocol_id: str) -> str:
    try:
        return GOLD_ELIGIBLE_COLUMN[protocol_id]
    except KeyError as exc:
        known = ", ".join(sorted(GOLD_ELIGIBLE_COLUMN))
        raise ValueError(f"No gold labels for {protocol_id!r}. Known: {known}") from exc


def evaluate_batch(
    protocol_id: str,
    mode: ScreenMode = "precise",
    split: SplitName = "holdout",
    max_patients: int | None = None,
    extractor: str = "rule_based",
) -> dict:
    """Run screening on a cohort slice and return aggregate metrics.

    Default extractor is rule-based. `extractor='llm'` is the one-shot
    hold-out LLM path (`evaluation/score_llm_holdout.py`). `extractor='llm2'`
    is the optional second-model path (`evaluation/score_llm2_holdout.py`).
    This function never writes the gold CSV.
    """
    if protocol_id not in PROTOCOL_FILES:
        known = ", ".join(sorted(PROTOCOL_FILES))
        raise ValueError(f"Unknown protocol_id {protocol_id!r}. Known: {known}")
    if extractor not in {"rule_based", "llm", "llm2"}:
        raise ValueError("extractor must be 'rule_based', 'llm', or 'llm2'")

    gold_col = _gold_column(protocol_id)
    if split == "holdout":
        frame = load_gold()
        # Frozen CSV has hf/ckd labels only. Newer protocols (t2d) are labelled
        # in memory from gold_rules.py and never written back.
        if gold_col not in frame.columns:
            from labeling.gold_rules import add_gold_labels

            frame = add_gold_labels(frame)
    else:
        frame = load_patients(split="development")
        # Development rows are not in the gold CSV; label them on the fly
        # from the same gold_rules module so prompt-tuning can use them later
        # without touching the hold-out report.
        from labeling.gold_rules import add_gold_labels

        frame = add_gold_labels(frame)

    if max_patients is not None:
        frame = frame.head(max_patients).copy()

    criteria = extract_protocol(protocol_id, extractor=extractor)
    profiles = iter_profiles(frame)
    results = [screen_one(patient, criteria, mode=mode) for patient in profiles]

    pred = pd.Series([int(r.eligible) for r in results], index=frame.index)
    p_elig = pd.Series([r.p_eligible for r in results], index=frame.index)
    y_true = frame[gold_col].to_numpy()
    y_pred = pred.to_numpy()

    work = frame.copy()
    work["y_pred"] = y_pred
    work["p_eligible"] = p_elig

    return {
        "disclaimer": "ALL PATIENT DATA ARE SYNTHETIC. Not for clinical use.",
        "protocol_id": protocol_id,
        "mode": mode,
        "split": split,
        "extractor": criteria.extractor,
        "n": int(len(work)),
        "overall": overall_metrics(y_true, y_pred),
        "subgroups": analyse_subgroups(work, gold_col, "y_pred"),
        "calibration": calibration_report(y_true, work["p_eligible"].to_numpy()),
        "criteria": criteria.model_dump(),
        "n_predicted_eligible": int(pred.sum()),
        "n_gold_eligible": int(frame[gold_col].sum()),
    }


def evaluate_request(req: EvaluateRequest) -> dict:
    return evaluate_batch(
        protocol_id=req.protocol_id,
        mode=req.mode,
        split=req.split,
        max_patients=req.max_patients,
    )
