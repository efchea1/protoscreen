"""One-shot second-model (llm2) evaluation on the frozen hold-out gold set.

Optional. Default provider is OpenAI (`OPENAI_API_KEY`). Set
`LLM2_PROVIDER=anthropic` and `ANTHROPIC_MODEL_2` for a second Anthropic
model. Reads `data/evaluation_gold_set.csv` (never writes it). Makes
**one** extract per protocol, then precise-screens all 500 hold-out
patients. Writes `reports/<protocol>_llm2.json`. Does **not** overwrite
`reports/*_llm.json`, gold, or `reports/evaluation_report.md`.

This is a single hold-out evaluation, not cross-validation. Do not relabel
gold. The project runs fully without the llm2 key.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server.env import get_openai_api_key, get_anthropic_api_key, load_env
from mcp_server.llm_extract import llm2_provider
from mcp_server.paths import GOLD_CSV, PROTOCOL_FILES, REPORTS_DIR
from mcp_server.tools import evaluate_batch

FROZEN_LLM_PROTOCOLS = ("hf-sglt2", "ckd-sglt2")
PROTOCOLS = tuple(PROTOCOL_FILES)


def llm2_available() -> bool:
    """True when the configured llm2 provider has a key. Never logs the key."""
    load_env()
    provider = llm2_provider()
    if provider in {"openai", "gpt"}:
        return bool(get_openai_api_key())
    if provider in {"anthropic", "claude"}:
        return bool(get_anthropic_api_key())
    return False


def llm2_meta() -> dict[str, str]:
    provider = llm2_provider()
    if provider in {"openai", "gpt"}:
        model = os.getenv("OPENAI_MODEL") or "gpt-4o"
        provider = "openai"
    else:
        model = os.getenv("ANTHROPIC_MODEL_2") or "claude-haiku-4-5"
        provider = "anthropic"
    return {"llm2_provider": provider, "llm2_model": model}


def score_protocol(protocol_id: str) -> dict:
    """llm2 extract + precise screen on the frozen hold-out set."""
    if protocol_id not in PROTOCOL_FILES:
        known = ", ".join(sorted(PROTOCOL_FILES))
        raise ValueError(f"Unknown protocol_id {protocol_id!r}. Known: {known}")
    report = evaluate_batch(
        protocol_id=protocol_id,
        mode="precise",
        split="holdout",
        extractor="llm2",
    )
    report["evaluation"] = "single_holdout"
    report["cross_validation"] = False
    report["gold_relabeled"] = False
    report["n_llm_calls"] = 1
    report.update(llm2_meta())
    report["note"] = (
        "Single hold-out evaluation (n=500, SYN-03001–SYN-03500). "
        "One llm2 extract per protocol, then precise screening. "
        "Gold labels were read, not rewritten. First-LLM JSON was not overwritten."
    )
    return report


def write_report(report: dict) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{report['protocol_id']}_llm2.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optional second-model hold-out score. Does not rewrite gold."
    )
    parser.add_argument("--protocol", choices=PROTOCOLS, action="append")
    parser.add_argument(
        "--write",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write reports/<protocol>_llm2.json (default: true).",
    )
    args = parser.parse_args()
    load_env()
    if not GOLD_CSV.is_file():
        raise SystemExit(f"Missing frozen gold set: {GOLD_CSV}")
    if not llm2_available():
        print(
            "llm2 skipped: no key for the configured provider "
            f"({llm2_provider()}). Set OPENAI_API_KEY, or "
            "LLM2_PROVIDER=anthropic with ANTHROPIC_API_KEY. "
            "Rule-based and first-LLM paths are unchanged."
        )
        print("  did not write data/evaluation_gold_set.csv")
        print("  did not write reports/evaluation_report.md")
        return

    protocols = tuple(args.protocol) if args.protocol else FROZEN_LLM_PROTOCOLS
    for protocol_id in protocols:
        report = score_protocol(protocol_id)
        overall = report["overall"]
        print(
            f"{protocol_id} llm2/precise hold-out: n={report['n']} "
            f"acc={overall['accuracy']} fnr={overall['fnr']} "
            f"ece={report['calibration']['ece']} "
            f"provider={report['llm2_provider']} model={report['llm2_model']}"
        )
        if args.write:
            path = write_report(report)
            print(f"  wrote {path}")
            print("  did not write data/evaluation_gold_set.csv")
            print("  did not write reports/*_llm.json")
            print("  did not write reports/evaluation_report.md")


if __name__ == "__main__":
    main()
