"""Fit isotonic calibration on development; report hold-out ECE and plots.

Does not rewrite gold labels or `reports/evaluation_report.md` precise/template
tables. Writes `reports/calibration_isotonic.json` and calibrated reliability
figures. Eligibility decisions are unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.recalibrate import calibrate_setting
from mcp_server.env import load_env
from mcp_server.paths import FIGURES_DIR, GOLD_CSV, REPORTS_DIR
from mcp_server.schemas import EligibilityCriteria
from mcp_server.tools import extract_protocol

SETTINGS = (
    ("hf-sglt2", "precise", "rule_based"),
    ("hf-sglt2", "template", "rule_based"),
    ("hf-sglt2", "precise", "llm"),
    ("ckd-sglt2", "precise", "rule_based"),
    ("ckd-sglt2", "template", "rule_based"),
    ("ckd-sglt2", "precise", "llm"),
)


def _json_ready(payload: dict) -> dict:
    skip = {"y_true_holdout", "p_raw_holdout", "p_cal_holdout", "y_pred_holdout"}
    return {key: value for key, value in payload.items() if key not in skip}


def _reliability_plot(reliability: list[dict], title: str, path: Path) -> None:
    table = [row for row in reliability if row["n"]]
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1, label="perfect")
    if table:
        x = [row["mean_confidence"] for row in table]
        y = [row["fraction_eligible"] for row in table]
        sizes = [max(20, row["n"]) for row in table]
        ax.scatter(x, y, s=sizes, color="#2F6B4F", zorder=3, label="bins")
        ax.plot(x, y, color="#2F6B4F", linewidth=1)
    ax.set_xlabel("Mean predicted P(eligible)")
    ax.set_ylabel("Fraction eligible (gold)")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _load_llm_criteria(protocol_id: str) -> EligibilityCriteria:
    cached = REPORTS_DIR / f"{protocol_id}_llm.json"
    if cached.is_file():
        payload = json.loads(cached.read_text(encoding="utf-8"))
        return EligibilityCriteria.model_validate(payload["criteria"])
    return extract_protocol(protocol_id, extractor="llm")


def _stem(protocol_id: str, mode: str, extractor: str) -> str:
    if extractor == "llm":
        return f"{protocol_id}_llm"
    return f"{protocol_id}_{mode}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Development-fit isotonic calibration")
    parser.add_argument("--skip-llm", action="store_true", help="Rule-based settings only")
    args = parser.parse_args()
    load_env()
    if not GOLD_CSV.is_file():
        raise SystemExit(f"Missing frozen gold set: {GOLD_CSV}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    for protocol_id, mode, extractor in SETTINGS:
        if args.skip_llm and extractor == "llm":
            continue
        criteria = (
            _load_llm_criteria(protocol_id)
            if extractor == "llm"
            else extract_protocol(protocol_id, extractor="rule_based")
        )
        result = calibrate_setting(
            protocol_id,
            mode,
            extractor=extractor,
            criteria=criteria,
        )
        hold = result["holdout"]
        print(
            f"{protocol_id} {extractor}/{mode}: "
            f"dev ECE {result['development']['ece_raw']} → "
            f"{result['development']['ece_calibrated']}; "
            f"hold-out ECE {hold['ece_raw']} → {hold['ece_calibrated']}"
        )
        stem = _stem(protocol_id, mode, extractor)
        _reliability_plot(
            hold["reliability_calibrated"],
            f"Reliability calibrated — {stem} (hold-out ECE {hold['ece_calibrated']})",
            FIGURES_DIR / f"reliability_{stem}_calibrated.png",
        )
        summaries.append(_json_ready(result))

    out = REPORTS_DIR / "calibration_isotonic.json"
    out.write_text(
        json.dumps(
            {
                "disclaimer": "ALL PATIENT DATA ARE SYNTHETIC. Not for clinical use.",
                "method": "isotonic",
                "fit_split": "development",
                "eval_split": "holdout",
                "gold_relabeled": False,
                "settings": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out}")
    print("Did not write data/evaluation_gold_set.csv")


if __name__ == "__main__":
    main()
