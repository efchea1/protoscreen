"""Zero-FNR charts must stay readable; they do not change stored metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from evaluation.run_evaluation import (
    PERFECT_RECALL_SUBTITLE,
    ZERO_BAR_HEIGHT,
    ZERO_FNR_NOTE,
    _all_near_zero,
    _bar_fnr,
    _bar_fnr_age,
    draw_fnr_bars,
)


def _chart_text(ax) -> str:
    parts = [ax.get_title() or ""]
    parts.extend(t.get_text() for t in ax.texts)
    return "\n".join(parts)


def test_zero_fnr_plot_shows_note_subtitle_and_visible_bars() -> None:
    fig, ax = draw_fnr_bars(
        labels=["Asian", "Black", "Hispanic", "White"],
        values=[0.0, 0.0, 0.0, 1e-9],
        title="FNR by race/ethnicity — hf-sglt2 / precise",
        color="#4C6A92",
        figsize=(7.2, 4.4),
    )
    try:
        text = _chart_text(ax)
        assert ZERO_FNR_NOTE in text
        assert PERFECT_RECALL_SUBTITLE in text
        assert "perfect recall" in text
        assert text.count("0.00") >= 4
        heights = [p.get_height() for p in ax.patches]
        assert heights
        assert all(h >= ZERO_BAR_HEIGHT for h in heights)
    finally:
        plt.close(fig)


def test_nonzero_fnr_plot_omits_zero_callout() -> None:
    values = [0.82, 0.75, 0.81, 0.80]
    assert not _all_near_zero(values)
    fig, ax = draw_fnr_bars(
        labels=["Asian", "Black", "Hispanic", "White"],
        values=values,
        title="FNR by race/ethnicity — ckd-sglt2 / template",
        color="#4C6A92",
        figsize=(7.2, 4.4),
    )
    try:
        text = _chart_text(ax)
        assert ZERO_FNR_NOTE not in text
        assert PERFECT_RECALL_SUBTITLE not in ax.get_title()
        assert "0.82" in text
    finally:
        plt.close(fig)


def test_zero_fnr_report_helpers_write_png(tmp_path: Path) -> None:
    report = {
        "subgroups": {
            "by_race_ethnicity": [
                {"group": "Asian", "fnr": 0.0},
                {"group": "Black", "fnr": 0.0},
            ],
            "by_age_band": [
                {"group": "18-49", "fnr": 0.0},
                {"group": "50-64", "fnr": 0.0},
                {"group": "65-74", "fnr": 0.0},
                {"group": "75+", "fnr": 0.0},
            ],
        }
    }
    race = tmp_path / "race.png"
    age = tmp_path / "age.png"
    _bar_fnr(report, "FNR by race/ethnicity — ckd-sglt2 / precise", race)
    _bar_fnr_age(report, "FNR by age band — ckd-sglt2 / precise", age)
    assert race.stat().st_size > 1000
    assert age.stat().st_size > 1000
