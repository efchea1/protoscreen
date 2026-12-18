"""One-shot LLM extractor evaluation on the frozen hold-out gold set.

Reads `data/evaluation_gold_set.csv` (never writes it). Makes **one** LLM
extract per protocol, then precise-screens all 500 hold-out patients.
Writes JSON under `reports/` and does **not** overwrite
`reports/evaluation_report.md`.

This is a single hold-out evaluation, not cross-validation. Do not relabel
gold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server.env import load_env
from mcp_server.paths import GOLD_CSV, PROTOCOL_FILES, REPORTS_DIR
from mcp_server.tools import evaluate_batch

# Default remains the two frozen LLM hold-out scores. t2d-sglt2 is opt-in.
FROZEN_LLM_PROTOCOLS = ("hf-sglt2", "ckd-sglt2")
PROTOCOLS = tuple(PROTOCOL_FILES)


def score_protocol(protocol_id: str) -> dict:
    """LLM extract + precise screen on the frozen hold-out set."""
    if protocol_id not in PROTOCOL_FILES:
        known = ", ".join(sorted(PROTOCOL_FILES))
        raise ValueError(f"Unknown protocol_id {protocol_id!r}. Known: {known}")
    report = evaluate_batch(
        protocol_id=protocol_id,
        mode="precise",
        split="holdout",
        extractor="llm",
    )
    report["evaluation"] = "single_holdout"
    report["cross_validation"] = False
    report["gold_relabeled"] = False
    report["n_llm_calls"] = 1
    report["note"] = (
        "Single hold-out evaluation (n=500, SYN-03001–SYN-03500). "
        "One LLM extract per protocol, then precise screening. "
        "Gold labels were read, not rewritten."
    )
    return report


def write_report(report: dict) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{report['protocol_id']}_llm.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-shot LLM hold-out score. Does not rewrite gold labels."
    )
    parser.add_argument("--protocol", choices=PROTOCOLS, action="append")
    parser.add_argument(
        "--write",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write reports/<protocol>_llm.json (default: true).",
    )
    args = parser.parse_args()
    load_env()
    if not GOLD_CSV.is_file():
        raise SystemExit(f"Missing frozen gold set: {GOLD_CSV}")

    protocols = tuple(args.protocol) if args.protocol else FROZEN_LLM_PROTOCOLS
    for protocol_id in protocols:
        report = score_protocol(protocol_id)
        overall = report["overall"]
        print(
            f"{protocol_id} llm/precise hold-out: n={report['n']} "
            f"acc={overall['accuracy']} fnr={overall['fnr']} "
            f"ece={report['calibration']['ece']}"
        )
        if args.write:
            path = write_report(report)
            print(f"  wrote {path}")
            print("  did not write data/evaluation_gold_set.csv")
            print("  did not write reports/evaluation_report.md")


if __name__ == "__main__":
    main()
