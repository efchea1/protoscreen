"""Run the full evaluation suite and write tables, JSON, and plots.

Default: both protocols, precise and template modes, hold-out gold set.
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
import seaborn as sns

from mcp_server.paths import FIGURES_DIR, REPORTS_DIR
from mcp_server.tools import evaluate_batch

PROTOCOLS = ("hf-sglt2", "ckd-sglt2")
MODES = ("precise", "template")


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _bar_fnr(report: dict, title: str, path: Path) -> None:
    rows = [r for r in report["subgroups"]["by_race_ethnicity"] if r["fnr"] is not None]
    labels = [r["group"] for r in rows]
    values = [r["fnr"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(labels, values, color="#4C6A92")
    ax.set_ylabel("False-negative rate")
    ax.set_title(title)
    ax.set_ylim(0, max(0.05, max(values) * 1.25 if values else 0.05))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _bar_fnr_age(report: dict, title: str, path: Path) -> None:
    order = ["18-49", "50-64", "65-74", "75+"]
    lookup = {r["group"]: r for r in report["subgroups"]["by_age_band"] if r["fnr"] is not None}
    labels = [band for band in order if band in lookup]
    values = [lookup[band]["fnr"] for band in labels]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(labels, values, color="#6B8F71")
    ax.set_ylabel("False-negative rate")
    ax.set_title(title)
    ax.set_ylim(0, max(0.05, max(values) * 1.25 if values else 0.05))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _reliability(report: dict, title: str, path: Path) -> None:
    table = [row for row in report["calibration"]["reliability"] if row["n"]]
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1, label="perfect")
    if table:
        x = [row["mean_confidence"] for row in table]
        y = [row["fraction_eligible"] for row in table]
        sizes = [max(20, row["n"]) for row in table]
        ax.scatter(x, y, s=sizes, color="#C44E52", zorder=3, label="bins")
        ax.plot(x, y, color="#C44E52", linewidth=1)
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


def _md_overall(overall: dict) -> str:
    return (
        "| metric | value |\n"
        "|---|---:|\n"
        f"| n | {overall['n']} |\n"
        f"| accuracy | {overall['accuracy']:.3f} |\n"
        f"| precision | {overall['precision']:.3f} |\n"
        f"| recall | {overall['recall']:.3f} |\n"
        f"| F1 | {overall['f1']:.3f} |\n"
        f"| FNR (wrongly excluded) | {overall['fnr']} |\n"
        f"| TP / FP / TN / FN | {overall['tp']} / {overall['fp']} / {overall['tn']} / {overall['fn']} |\n"
    )


def _md_groups(rows: list[dict], heading: str) -> str:
    lines = [
        f"| {heading} | n | accuracy | FNR | FNR 95% CI | true eligible |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        ci = row.get("fnr_ci95") or [None, None]
        fnr = "—" if row["fnr"] is None else f"{row['fnr']:.3f}"
        ci_txt = "—" if ci[0] is None or ci[1] is None else f"{ci[0]}–{ci[1]}"
        lines.append(
            f"| {row['group']} | {row['n']} | {row['accuracy']:.3f} | {fnr} | "
            f"{ci_txt} | {row['n_true_eligible']} |"
        )
    return "\n".join(lines)


def build_markdown(payloads: dict) -> str:
    lines = [
        "# ProtoScreen evaluation report",
        "",
        "ALL PATIENT DATA ARE SYNTHETIC. Not for clinical use.",
        "",
        "Hold-out set: 500 patients (SYN-03001 to SYN-03500), seed 42.",
        "Gold labels: `labeling/gold_rules.py`, independent of the extractor.",
        "",
        "- **precise**: apply extracted numeric thresholds.",
        "- **template**: substitute binary flags (CKD / obesity / diabetes) for lab cuts.",
        "",
    ]
    for protocol in PROTOCOLS:
        lines.append(f"## {protocol}")
        lines.append("")
        for mode in MODES:
            report = payloads[f"{protocol}:{mode}"]
            overall = report["overall"]
            cal = report["calibration"]
            gaps = report["subgroups"]
            lines.append(f"### {mode}")
            lines.append("")
            lines.append(_md_overall(overall))
            lines.append("")
            lines.append(f"ECE: **{cal['ece']}**. Brier: {cal['brier']}.")
            for key, label in (
                ("equity_gap_sex", "Sex FNR gap"),
                ("equity_gap_race", "Race FNR gap"),
                ("equity_gap_age", "Age-band FNR gap"),
            ):
                gap = gaps[key]
                if gap.get("gap") is None:
                    lines.append(f"{label}: not computed (a group had fewer than {gap.get('min_n', 20)} true-eligible patients).")
                else:
                    lines.append(
                        f"{label}: **{gap['gap']}** "
                        f"({gap['max_group']} {gap['max_fnr']} vs {gap['min_group']} {gap['min_fnr']})."
                    )
            lines.append("")
            lines.append(_md_groups(report["subgroups"]["by_sex"], "sex"))
            lines.append("")
            lines.append(_md_groups(report["subgroups"]["by_race_ethnicity"], "race/ethnicity"))
            lines.append("")
            lines.append(_md_groups(report["subgroups"]["by_age_band"], "age band"))
            lines.append("")
            lines.append("| condition | n present | FNR present | n absent | FNR absent |")
            lines.append("|---|---:|---:|---:|---:|")
            for row in report["subgroups"]["by_condition"]:
                present = row["present"] or {}
                absent = row["absent"] or {}
                lines.append(
                    f"| {row['condition']} | {present.get('n', 0)} | {present.get('fnr')} | "
                    f"{absent.get('n', 0)} | {absent.get('fnr')} |"
                )
            lines.append("")
    lines.append("See `docs/methods.md` for the generator, seeds, and limitations.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=PROTOCOLS, action="append")
    parser.add_argument("--mode", choices=MODES, action="append")
    args = parser.parse_args()
    protocols = tuple(args.protocol) if args.protocol else PROTOCOLS
    modes = tuple(args.mode) if args.mode else MODES

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="ticks")

    payloads = {}
    for protocol in protocols:
        for mode in modes:
            report = evaluate_batch(protocol_id=protocol, mode=mode, split="holdout")
            key = f"{protocol}:{mode}"
            payloads[key] = report
            _write_json(REPORTS_DIR / f"{protocol}_{mode}.json", report)
            _bar_fnr(
                report,
                f"FNR by race/ethnicity — {protocol} / {mode}",
                FIGURES_DIR / f"fnr_race_{protocol}_{mode}.png",
            )
            _bar_fnr_age(
                report,
                f"FNR by age band — {protocol} / {mode}",
                FIGURES_DIR / f"fnr_age_{protocol}_{mode}.png",
            )
            _reliability(
                report,
                f"Reliability — {protocol} / {mode} (ECE {report['calibration']['ece']})",
                FIGURES_DIR / f"reliability_{protocol}_{mode}.png",
            )
            print(f"{key}: n={report['n']} acc={report['overall']['accuracy']} "
                  f"fnr={report['overall']['fnr']} ece={report['calibration']['ece']}")

    if set(payloads) >= {f"{p}:{m}" for p in PROTOCOLS for m in MODES}:
        markdown = build_markdown(payloads)
        (REPORTS_DIR / "evaluation_report.md").write_text(markdown, encoding="utf-8")
        print(f"\nWrote {REPORTS_DIR / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()
