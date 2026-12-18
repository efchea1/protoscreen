"""Mocked tests for the one-shot LLM hold-out scorer.

Live Anthropic calls are not made here. Gold labels are read, never rewritten.
"""

from __future__ import annotations

import inspect

from mcp_server.extractor import extract_protocol as extract_rule_based
from mcp_server.paths import GOLD_CSV
from mcp_server.tools import evaluate_batch

from evaluation import score_llm_holdout
from evaluation.score_llm_holdout import score_protocol


def test_evaluate_batch_default_stays_rule_based() -> None:
    report = evaluate_batch(
        protocol_id="ckd-sglt2",
        mode="precise",
        split="holdout",
        max_patients=15,
    )
    assert report["extractor"] == "rule_based"
    assert report["split"] == "holdout"
    assert report["overall"]["accuracy"] == 1.0


def test_evaluate_batch_llm_extractor_flag(monkeypatch) -> None:
    seen: dict[str, str] = {}

    def fake_extract(protocol_id: str, extractor: str = "rule_based"):
        seen["extractor"] = extractor
        seen["protocol_id"] = protocol_id
        return extract_rule_based(protocol_id)

    monkeypatch.setattr("mcp_server.tools.extract_protocol", fake_extract)
    gold_before = GOLD_CSV.read_bytes()
    report = evaluate_batch(
        protocol_id="hf-sglt2",
        mode="precise",
        split="holdout",
        max_patients=20,
        extractor="llm",
    )
    assert seen["extractor"] == "llm"
    assert report["n"] == 20
    assert report["split"] == "holdout"
    assert GOLD_CSV.read_bytes() == gold_before


def test_score_protocol_is_single_holdout(monkeypatch) -> None:
    monkeypatch.setattr(
        "mcp_server.tools.extract_protocol",
        lambda protocol_id, extractor="rule_based": extract_rule_based(protocol_id),
    )
    gold_before = GOLD_CSV.read_bytes()
    report = score_protocol("ckd-sglt2")
    assert report["evaluation"] == "single_holdout"
    assert report["cross_validation"] is False
    assert report["gold_relabeled"] is False
    assert report["n"] == 500
    assert report["split"] == "holdout"
    assert report["n_llm_calls"] == 1
    assert GOLD_CSV.read_bytes() == gold_before


def test_score_script_does_not_write_gold_or_frozen_report() -> None:
    source = inspect.getsource(score_llm_holdout)
    assert "evaluation_report.md" in source
    assert "did not write reports/evaluation_report.md" in source
    assert "to_csv" not in source
    assert "GOLD_CSV.write" not in source
