"""ProtoScreen MCP server.

Tools:
  extract_eligibility  Protocol text → structured criteria + risk flags + citations
  screen_patient       Patient + criteria → decision, reasoning, confidence, citations
  evaluate_batch       Hold-out (or development) aggregate accuracy / equity / calibration

All patient data are synthetic. Not for clinical use.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastmcp import FastMCP

from mcp_server.env import load_env

from mcp_server.schemas import EligibilityCriteria, PatientProfile, ScreenMode, SplitName
from mcp_server.tools import extract_eligibility as extract_tool
from mcp_server.tools import evaluate_batch as evaluate_tool
from mcp_server.tools import screen_one

mcp = FastMCP(
    name="ProtoScreen",
    instructions=(
        "Protocol risk and eligibility screener for fully synthetic patients. "
        "Use extract_eligibility, then screen_patient. evaluate_batch scores a "
        "held-out synthetic cohort. Not for clinical use. No real PHI."
    ),
)


@mcp.tool
def extract_eligibility(
    protocol_text: str,
    protocol_id: str | None = None,
    extractor: str = "rule_based",
) -> dict:
    """Extract structured inclusion/exclusion criteria from protocol eligibility text.

    Returns criteria, risk flags, and verbatim citations. Default extractor is
    rule-based and offline. extractor='llm' calls Anthropic with a strict
    JSON schema; citations must be exact spans of the protocol text.
    """
    criteria = extract_tool(protocol_text, protocol_id=protocol_id, extractor=extractor)
    return criteria.model_dump()


@mcp.tool
def screen_patient(
    patient: PatientProfile,
    criteria: EligibilityCriteria,
    mode: ScreenMode = "precise",
) -> dict:
    """Screen one synthetic patient against structured eligibility criteria.

    mode='precise' applies numeric lab thresholds. mode='template' substitutes
    binary disease flags (the template-exclusion baseline used in evaluation).
    """
    return screen_one(patient, criteria, mode=mode).model_dump()


@mcp.tool
def evaluate_batch(
    protocol_id: str,
    mode: ScreenMode = "precise",
    split: SplitName = "holdout",
    max_patients: int | None = None,
) -> dict:
    """Screen a synthetic cohort slice and return accuracy, subgroup gaps, and calibration.

    protocol_id is 'hf-sglt2', 'ckd-sglt2', or 't2d-sglt2'. Default split is the
    500-patient hold-out gold set.
    """
    return evaluate_tool(
        protocol_id=protocol_id,
        mode=mode,
        split=split,
        max_patients=max_patients,
    )


def main() -> None:
    load_env()
    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
