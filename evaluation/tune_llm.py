"""Development-only prompt-tuning loop for the LLM extractor.

Extracts structured criteria from a protocol with the LLM (one call), then
screens a sample of **development** patients against those criteria and
compares the decisions to gold labels computed on the fly.

This script refuses hold-out rows. It never reads `evaluation_gold_set.csv`
and never writes the committed hold-out report. Do not use it to score
the 500-patient frozen set.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from data.generate_synthetic_patients import N_DEVELOPMENT
from evaluation.metrics import overall_metrics
from labeling.gold_rules import add_gold_labels
from mcp_server.cohort import _profile, load_patients
from mcp_server.env import load_env
from mcp_server.extractor import extract_protocol as extract_rule_based
from mcp_server.llm_client import LLMClient
from mcp_server.llm_extract import extract_eligibility_llm
from mcp_server.paths import (
    GOLD_ELIGIBLE_COLUMN,
    GOLD_REASON_COLUMN,
    PROTOCOL_FILES,
    TUNING_DIR,
    load_protocol_text,
)
from mcp_server.screener import screen_patient

PROTOCOLS = tuple(PROTOCOL_FILES)


class HoldoutGuardError(RuntimeError):
    """Raised if a tuning run would touch hold-out patients."""


def _patient_number(patient_id: str) -> int:
    return int(str(patient_id).split("-")[1])


def assert_development_only(frame: pd.DataFrame) -> None:
    """Refuse any hold-out row. Development ids are SYN-00001 .. SYN-03000."""
    if "split" in frame.columns and (frame["split"] != "development").any():
        bad = frame.loc[frame["split"] != "development", "patient_id"].tolist()
        raise HoldoutGuardError(
            f"Refusing to tune: sample is not development-only. Offending ids: {bad[:8]}"
        )
    numbers = frame["patient_id"].map(_patient_number)
    leaked = frame.loc[numbers > N_DEVELOPMENT, "patient_id"].tolist()
    if leaked:
        raise HoldoutGuardError(
            f"Refusing to tune: hold-out patient_ids (SYN-{N_DEVELOPMENT + 1:05d}+) "
            f"in sample: {leaked[:8]}"
        )


def load_development_sample(n: int, seed: int) -> pd.DataFrame:
    """Load development patients only. Never opens the hold-out gold CSV."""
    if n < 1:
        raise ValueError("n must be at least 1")
    frame = load_patients(split="development")
    assert_development_only(frame)
    if n < len(frame):
        frame = frame.sample(n=n, random_state=seed)
    labeled = add_gold_labels(frame.reset_index(drop=True))
    assert_development_only(labeled)
    return labeled


def _criteria_digest(criteria) -> list[dict[str, Any]]:
    rows = []
    for item in criteria.inclusion + criteria.exclusion:
        rows.append(
            {
                "id": item.id,
                "kind": item.kind,
                "logic": item.logic,
                "predicates": [p.model_dump() for p in item.predicates],
                "citation": item.citation,
            }
        )
    return rows


def _error_rows(
    frame: pd.DataFrame,
    results: list,
    gold_col: str,
    reason_col: str,
) -> list[dict[str, Any]]:
    errors = []
    for (_, row), result in zip(frame.iterrows(), results, strict=True):
        gold = int(row[gold_col])
        pred = int(result.eligible)
        if gold == pred:
            continue
        errors.append(
            {
                "patient_id": row["patient_id"],
                "error": "fn" if gold == 1 and pred == 0 else "fp",
                "gold": gold,
                "predicted": pred,
                "gold_reason": row[reason_col],
                "failed_criteria": list(result.failed_criteria),
            }
        )
    return errors


def _pattern_table(errors: list[dict[str, Any]]) -> dict[str, Any]:
    fn = [e for e in errors if e["error"] == "fn"]
    fp = [e for e in errors if e["error"] == "fp"]
    return {
        "n_fn": len(fn),
        "n_fp": len(fp),
        "fn_by_gold_reason": dict(Counter(e["gold_reason"] for e in fn).most_common(12)),
        "fp_by_gold_reason": dict(Counter(e["gold_reason"] for e in fp).most_common(12)),
        "fn_by_failed_criteria": dict(
            Counter(",".join(e["failed_criteria"]) or "(none)" for e in fn).most_common(12)
        ),
        "examples": errors[:15],
    }


def run_tuning(
    protocol_id: str,
    n: int = 50,
    seed: int = 42,
    *,
    client: LLMClient | None = None,
    patients: pd.DataFrame | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Tune/score the LLM extractor on a development sample only."""
    if protocol_id not in PROTOCOL_FILES:
        known = ", ".join(PROTOCOLS)
        raise ValueError(f"Unknown protocol_id {protocol_id!r}. Known: {known}")

    frame = patients.copy() if patients is not None else load_development_sample(n, seed)
    if "gold_eligible_hf" not in frame.columns:
        frame = add_gold_labels(frame)
    assert_development_only(frame)

    gold_col = GOLD_ELIGIBLE_COLUMN[protocol_id]
    reason_col = GOLD_REASON_COLUMN[protocol_id]
    protocol_text = load_protocol_text(protocol_id)

    llm_criteria = extract_eligibility_llm(
        protocol_text,
        protocol_id=protocol_id,
        client=client,
    )
    rule_criteria = extract_rule_based(protocol_id)

    results = [screen_patient(_profile(row), llm_criteria, mode="precise") for _, row in frame.iterrows()]
    y_true = frame[gold_col].to_numpy()
    y_pred = [int(r.eligible) for r in results]
    overall = overall_metrics(y_true, y_pred)
    errors = _error_rows(frame, results, gold_col, reason_col)

    report = {
        "disclaimer": (
            "ALL PATIENT DATA ARE SYNTHETIC. Development-only LLM tuning. "
            "Not a hold-out score. Not for clinical use."
        ),
        "split": "development",
        "protocol_id": protocol_id,
        "n": int(len(frame)),
        "seed": seed,
        "extractor": "llm",
        "patient_id_min": str(frame["patient_id"].min()),
        "patient_id_max": str(frame["patient_id"].max()),
        "overall": overall,
        "error_patterns": _pattern_table(errors),
        "llm_criteria": _criteria_digest(llm_criteria),
        "rule_based_criteria": _criteria_digest(rule_criteria),
        "n_llm_calls": 1,
    }

    if write:
        TUNING_DIR.mkdir(parents=True, exist_ok=True)
        path = TUNING_DIR / f"{protocol_id}_n{len(frame)}_seed{seed}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        report["written_to"] = str(path)

    return report


def _print_report(report: dict[str, Any]) -> None:
    overall = report["overall"]
    patterns = report["error_patterns"]
    print(report["disclaimer"])
    print(f"protocol={report['protocol_id']}  split={report['split']}  n={report['n']}")
    print(
        f"accuracy={overall['accuracy']:.3f}  "
        f"precision={overall['precision']:.3f}  "
        f"recall={overall['recall']:.3f}  "
        f"FNR={overall['fnr']}  "
        f"TP/FP/TN/FN={overall['tp']}/{overall['fp']}/{overall['tn']}/{overall['fn']}"
    )
    print(f"false negatives={patterns['n_fn']}  false positives={patterns['n_fp']}")
    if patterns["fn_by_gold_reason"]:
        print("FN by gold reason:", patterns["fn_by_gold_reason"])
    if patterns["fp_by_gold_reason"]:
        print("FP by gold reason:", patterns["fp_by_gold_reason"])
    if report.get("written_to"):
        print(f"Wrote {report['written_to']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LLM extractor prompt-tuning on the development split only."
    )
    parser.add_argument(
        "--protocol",
        choices=PROTOCOLS,
        action="append",
        help="Repeatable. Default: both protocols.",
    )
    parser.add_argument("--n", type=int, default=50, help="Development sample size (default 50).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print metrics only; do not write reports/tuning/.",
    )
    args = parser.parse_args()
    if args.n < 1:
        raise SystemExit("--n must be at least 1")

    load_env()
    protocols = tuple(args.protocol) if args.protocol else PROTOCOLS
    for protocol_id in protocols:
        report = run_tuning(
            protocol_id,
            n=args.n,
            seed=args.seed,
            write=not args.no_write,
        )
        _print_report(report)
        print()


if __name__ == "__main__":
    main()
