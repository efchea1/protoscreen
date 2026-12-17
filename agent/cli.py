"""Deterministic, approval-gated CLI over ProtoScreen tools.

This is not a model. It routes a small set of natural-language patterns onto
the same functions the MCP server exposes, and refuses to print a final
enrolment recommendation unless --approve is set.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server.cohort import load_gold, load_patients
from mcp_server.env import load_env
from mcp_server.schemas import PatientProfile
from mcp_server.tools import extract_protocol, screen_one

DISCLAIMER = "ALL PATIENT DATA ARE SYNTHETIC. Not for clinical use."


def _load_patient(patient_id: str) -> PatientProfile:
    for loader in (load_gold, load_patients):
        try:
            df = loader()
        except FileNotFoundError:
            continue
        hit = df[df["patient_id"] == patient_id]
        if len(hit):
            row = hit.iloc[0]
            return PatientProfile.model_validate(row.to_dict())
    raise SystemExit(f"Unknown patient_id {patient_id}")


def route(query: str, extractor: str = "rule_based") -> dict:
    text = query.strip()
    lowered = text.lower()
    protocol_id = "ckd-sglt2" if "ckd" in lowered else "hf-sglt2"
    if "llm" in lowered:
        extractor = "llm"
    patient_match = re.search(r"SYN-\d{5}", text, re.IGNORECASE)
    if patient_match:
        patient = _load_patient(patient_match.group(0).upper())
        criteria = extract_protocol(protocol_id, extractor=extractor)
        result = screen_one(patient, criteria, mode="precise")
        return {
            "tool": "screen_patient",
            "protocol_id": protocol_id,
            "extractor": extractor,
            "result": result.model_dump(),
        }
    if "extract" in lowered:
        from mcp_server.paths import load_protocol_text
        from mcp_server.tools import extract_eligibility

        criteria = extract_eligibility(
            load_protocol_text(protocol_id),
            protocol_id=protocol_id,
            extractor=extractor,
        )
        return {
            "tool": "extract_eligibility",
            "extractor": extractor,
            "criteria": criteria.model_dump(),
        }
    if "evaluate" in lowered:
        from mcp_server.tools import evaluate_batch

        return {
            "tool": "evaluate_batch",
            "result": evaluate_batch(protocol_id=protocol_id, mode="precise", split="holdout"),
        }
    raise SystemExit(
        "Could not route query. Try: 'extract hf-sglt2', "
        "'screen SYN-03001 on ckd', or 'evaluate hf-sglt2'."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ProtoScreen approval-gated CLI")
    parser.add_argument("query")
    parser.add_argument(
        "--extractor",
        choices=("rule_based", "llm"),
        default="rule_based",
        help="rule_based (default, offline) or llm (requires ANTHROPIC_API_KEY).",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Required to print a final eligible/ineligible recommendation.",
    )
    args = parser.parse_args()
    load_env()
    print(DISCLAIMER)
    payload = route(args.query, extractor=args.extractor)
    if payload.get("tool") == "screen_patient" and not args.approve:
        preview = {
            "tool": payload["tool"],
            "protocol_id": payload["protocol_id"],
            "patient_id": payload["result"]["patient_id"],
            "confidence": payload["result"]["confidence"],
            "failed_criteria": payload["result"]["failed_criteria"],
            "status": "held for approval",
        }
        print(json.dumps(preview, indent=2))
        print("\nRe-run with --approve to emit the eligibility decision.")
        return
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
