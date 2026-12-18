"""Mocked tests for the optional second-model (llm2) hold-out scorer.

Live OpenAI/Anthropic calls are not made here. Gold labels are read,
never rewritten. First-LLM JSON is not overwritten.
"""

from __future__ import annotations

import inspect

from mcp_server.extractor import extract_protocol as extract_rule_based
from mcp_server.llm_client import OpenAILLMClient
from mcp_server.llm_extract import extract_eligibility_llm
from mcp_server.paths import GOLD_CSV, REPORTS_DIR
from mcp_server.tools import evaluate_batch

from evaluation import score_llm2_holdout
from evaluation.score_llm2_holdout import score_protocol
from tests.test_llm_extract import PROTOCOL, VALID_PAYLOAD, MockLLMClient


def test_evaluate_batch_accepts_llm2(monkeypatch) -> None:
    seen: dict[str, str] = {}

    def fake_extract(protocol_id: str, extractor: str = "rule_based"):
        seen["extractor"] = extractor
        return extract_rule_based(protocol_id)

    monkeypatch.setattr("mcp_server.tools.extract_protocol", fake_extract)
    gold_before = GOLD_CSV.read_bytes()
    first_llm = (REPORTS_DIR / "hf-sglt2_llm.json").read_bytes()
    report = evaluate_batch(
        protocol_id="hf-sglt2",
        mode="precise",
        split="holdout",
        max_patients=20,
        extractor="llm2",
    )
    assert seen["extractor"] == "llm2"
    assert report["n"] == 20
    assert GOLD_CSV.read_bytes() == gold_before
    assert (REPORTS_DIR / "hf-sglt2_llm.json").read_bytes() == first_llm


def test_score_protocol_llm2_is_single_holdout(monkeypatch) -> None:
    monkeypatch.setattr(
        "mcp_server.tools.extract_protocol",
        lambda protocol_id, extractor="rule_based": extract_rule_based(protocol_id),
    )
    gold_before = GOLD_CSV.read_bytes()
    first_llm = (REPORTS_DIR / "ckd-sglt2_llm.json").read_bytes()
    report = score_protocol("ckd-sglt2")
    assert report["evaluation"] == "single_holdout"
    assert report["cross_validation"] is False
    assert report["gold_relabeled"] is False
    assert report["n"] == 500
    assert report["n_llm_calls"] == 1
    assert GOLD_CSV.read_bytes() == gold_before
    assert (REPORTS_DIR / "ckd-sglt2_llm.json").read_bytes() == first_llm


def test_mocked_llm2_extract_stamps_extractor() -> None:
    client = MockLLMClient(VALID_PAYLOAD)
    criteria = extract_eligibility_llm(
        PROTOCOL, protocol_id="toy", client=client, extractor="llm2"
    )
    assert criteria.extractor == "llm2"
    assert client.calls


def test_openai_client_does_not_store_key(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-value")
    client = OpenAILLMClient(model="gpt-4o")
    assert "api_key" not in vars(client)
    assert "sk-test-secret-value" not in repr(client)
    assert "sk-test-secret-value" not in str(client)


def test_llm2_script_does_not_write_gold_or_first_llm() -> None:
    source = inspect.getsource(score_llm2_holdout)
    assert "evaluation_report.md" in source
    assert "did not write reports/evaluation_report.md" in source
    assert "to_csv" not in source
    assert "GOLD_CSV.write" not in source
    assert "_llm.json" in source
    assert "did not write reports/*_llm.json" in source
