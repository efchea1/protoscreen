"""Approval-gated CLI over ProtoScreen tools.

Default: deterministic offline dispatcher (no model). Optional `--agent`
runs an Anthropic tool-calling loop over extract_eligibility, screen_patient,
and evaluate_batch. A final enrolment recommendation is not printed unless
`--approve` is set. Rule-based extraction remains the default.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.loop import hold_for_approval, load_patient, run_tool_loop
from mcp_server.env import load_env
from mcp_server.schemas import PatientProfile
from mcp_server.tools import extract_protocol, screen_one

DISCLAIMER = "ALL PATIENT DATA ARE SYNTHETIC. Not for clinical use."


def _load_patient(patient_id: str) -> PatientProfile:
    return load_patient(patient_id)


def route(query: str, extractor: str = "rule_based") -> dict:
    """Offline dispatcher over the same three tools. No model required."""
    text = query.strip()
    lowered = text.lower()
    if "ckd" in lowered:
        protocol_id = "ckd-sglt2"
    elif "t2d" in lowered or "diabetes" in lowered:
        protocol_id = "t2d-sglt2"
    else:
        protocol_id = "hf-sglt2"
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
            "router": "offline",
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
            "router": "offline",
        }
    if "evaluate" in lowered:
        from mcp_server.tools import evaluate_batch

        return {
            "tool": "evaluate_batch",
            "result": evaluate_batch(
                protocol_id=protocol_id, mode="precise", split="holdout"
            ),
            "router": "offline",
        }
    raise SystemExit(
        "Could not dispatch query. Try: 'extract hf-sglt2', "
        "'screen SYN-03001 on ckd', or 'evaluate hf-sglt2'. "
        "Or pass --agent for the Anthropic tool-calling loop."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ProtoScreen approval-gated CLI")
    parser.add_argument("query")
    parser.add_argument(
        "--extractor",
        choices=("rule_based", "llm", "llm2"),
        default="rule_based",
        help="rule_based (default, offline), llm (ANTHROPIC_API_KEY), or llm2 (OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help="Anthropic tool-calling loop over extract/screen/evaluate. Optional.",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Required to print a final eligible/ineligible recommendation.",
    )
    args = parser.parse_args()
    load_env()
    print(DISCLAIMER)
    if args.agent:
        payload = run_tool_loop(
            args.query, extractor=args.extractor, approve=args.approve
        )
    else:
        payload = route(args.query, extractor=args.extractor)
    if payload.get("tool") == "screen_patient" and not args.approve:
        print(json.dumps(hold_for_approval(payload), indent=2, default=str))
        print("\nRe-run with --approve to emit the eligibility decision.")
        return
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
