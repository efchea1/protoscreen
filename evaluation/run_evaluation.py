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

PROTOCOLS = ("hf-sglt2", "ckd-sglt2", "t2d-sglt2")
# Frozen markdown body covers hf/ckd only (LLM + calibration appendices).
FROZEN_REPORT_PROTOCOLS = ("hf-sglt2", "ckd-sglt2")
MODES = ("precise", "template")

# Near-zero FNR still needs a readable chart: bars at 0 vanish on the axis.
ZERO_FNR_ATOL = 1e-6
ZERO_BAR_HEIGHT = 0.018
ZERO_FNR_NOTE = "FNR = 0.00 — no false negatives"
PERFECT_RECALL_SUBTITLE = (
    "A flat line (FNR = 0) means perfect recall on that subgroup."
)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _all_near_zero(values: list[float]) -> bool:
    return bool(values) and all(abs(v) <= ZERO_FNR_ATOL for v in values)


def draw_fnr_bars(
    labels: list[str],
    values: list[float],
    title: str,
    color: str,
    figsize: tuple[float, float],
):
    """Build a subgroup FNR chart. Zero rates stay labeled instead of vanishing.

    Display stubs and annotations do not change the stored metrics.
    """
    fig, ax = plt.subplots(figsize=figsize)
    all_zero = _all_near_zero(values)
    display = [
        ZERO_BAR_HEIGHT if abs(v) <= ZERO_FNR_ATOL else v for v in values
    ]
    bars = ax.bar(
        labels,
        display,
        color=color,
        edgecolor=color,
        linewidth=0.8,
        alpha=0.45 if all_zero else 1.0,
        zorder=2,
    )
    xs = list(range(len(labels)))
    if all_zero:
        ax.plot(
            xs,
            values,
            color=color,
            marker="o",
            markersize=8,
            linewidth=1.8,
            zorder=3,
            clip_on=False,
        )

    for bar, val, height in zip(bars, values, display):
        ax.annotate(
            f"{val:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylabel("False-negative rate")
    if all_zero:
        ax.set_title(f"{title}\n{PERFECT_RECALL_SUBTITLE}", fontsize=11)
        ax.set_ylim(0, 0.28)
        ax.text(
            0.5,
            0.58,
            ZERO_FNR_NOTE,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=11,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "#F7F3EA",
                "edgecolor": "#C4BBA8",
            },
        )
    else:
        ax.set_title(title)
        ymax = max(0.05, max(values) * 1.25 if values else 0.05)
        ax.set_ylim(0, ymax)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


def _plot_fnr_bars(
    labels: list[str],
    values: list[float],
    title: str,
    path: Path,
    color: str,
    figsize: tuple[float, float],
) -> None:
    fig, _ax = draw_fnr_bars(labels, values, title, color, figsize)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _bar_fnr(report: dict, title: str, path: Path) -> None:
    rows = [r for r in report["subgroups"]["by_race_ethnicity"] if r["fnr"] is not None]
    labels = [r["group"] for r in rows]
    values = [float(r["fnr"]) for r in rows]
    _plot_fnr_bars(labels, values, title, path, color="#4C6A92", figsize=(7.2, 4.4))


def _bar_fnr_age(report: dict, title: str, path: Path) -> None:
    order = ["18-49", "50-64", "65-74", "75+"]
    lookup = {
        r["group"]: r for r in report["subgroups"]["by_age_band"] if r["fnr"] is not None
    }
    labels = [band for band in order if band in lookup]
    values = [float(lookup[band]["fnr"]) for band in labels]
    _plot_fnr_bars(labels, values, title, path, color="#6B8F71", figsize=(6.4, 4.4))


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


def write_fnr_figures(report: dict, protocol: str, mode: str) -> None:
    """Redraw race/age FNR plots for one protocol/mode from a saved report."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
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
                    lines.append(
                        f"{label}: not computed (a group had fewer than "
                        f"{gap.get('min_n', 20)} true-eligible patients)."
                    )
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
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help=(
            "Redraw plots from existing reports/*.json. Does not re-score, "
            "rewrite gold, or overwrite evaluation_report.md."
        ),
    )
    args = parser.parse_args()
    protocols = tuple(args.protocol) if args.protocol else PROTOCOLS
    modes = tuple(args.mode) if args.mode else MODES

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="ticks")

    payloads = {}
    for protocol in protocols:
        for mode in modes:
            key = f"{protocol}:{mode}"
            json_path = REPORTS_DIR / f"{protocol}_{mode}.json"
            if args.figures_only:
                report = json.loads(json_path.read_text(encoding="utf-8"))
            else:
                report = evaluate_batch(protocol_id=protocol, mode=mode, split="holdout")
                _write_json(json_path, report)
            payloads[key] = report
            write_fnr_figures(report, protocol, mode)
            _reliability(
                report,
                f"Reliability — {protocol} / {mode} (ECE {report['calibration']['ece']})",
                FIGURES_DIR / f"reliability_{protocol}_{mode}.png",
            )
            print(
                f"{key}: n={report['n']} acc={report['overall']['accuracy']} "
                f"fnr={report['overall']['fnr']} ece={report['calibration']['ece']}"
            )

    if args.figures_only:
        print("figures-only: did not rewrite gold or evaluation_report.md")
        return

    frozen_keys = {f"{p}:{m}" for p in FROZEN_REPORT_PROTOCOLS for m in MODES}
    # Do not rebuild evaluation_report.md when t2d is in the run: the frozen
    # hf/ckd body plus LLM/calibration appendices must stay intact.
    if frozen_keys <= set(payloads) and not any(k.startswith("t2d-sglt2") for k in payloads):
        markdown = build_markdown(payloads)
        (REPORTS_DIR / "evaluation_report.md").write_text(markdown, encoding="utf-8")
        print(f"\nWrote {REPORTS_DIR / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()
