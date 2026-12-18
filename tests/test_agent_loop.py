"""Mocked Anthropic tool-calling loop. No live API calls."""

from __future__ import annotations

from agent.loop import (
    LoopTurn,
    ToolCall,
    execute_tool,
    hold_for_approval,
    redact_screen_result,
    run_tool_loop,
)
from mcp_server.paths import GOLD_CSV


class ScriptedLoopClient:
    def __init__(self, turns: list[LoopTurn]) -> None:
        self.turns = list(turns)
        self.n_calls = 0

    def complete(self, *, system: str, messages: list, tools: list) -> LoopTurn:
        assert tools, "tool schemas must be provided"
        assert "extract_eligibility" in system or any(
            t.get("name") == "extract_eligibility" for t in tools
        )
        if self.n_calls >= len(self.turns):
            return LoopTurn(stop_reason="end_turn", content=[], text="done")
        turn = self.turns[self.n_calls]
        self.n_calls += 1
        return turn


def test_execute_tool_screen_rule_based() -> None:
    payload = execute_tool(
        "screen_patient",
        {"patient_id": "SYN-00032", "protocol_id": "hf-sglt2"},
        default_extractor="rule_based",
    )
    assert payload["tool"] == "screen_patient"
    assert payload["extractor"] == "rule_based"
    assert "eligible" in payload["result"]
    assert payload["result"]["patient_id"] == "SYN-00032"


def test_tool_loop_holds_decision_without_approve() -> None:
    client = ScriptedLoopClient(
        [
            LoopTurn(
                stop_reason="tool_use",
                content=[
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "screen_patient",
                        "input": {
                            "patient_id": "SYN-00032",
                            "protocol_id": "hf-sglt2",
                        },
                    }
                ],
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="screen_patient",
                        input={
                            "patient_id": "SYN-00032",
                            "protocol_id": "hf-sglt2",
                        },
                    )
                ],
            ),
            LoopTurn(stop_reason="end_turn", content=[], text="held"),
        ]
    )
    payload = run_tool_loop(
        "Screen SYN-00032 on the heart-failure protocol",
        extractor="rule_based",
        approve=False,
        client=client,
    )
    assert payload["tool"] == "screen_patient"
    assert payload["status"] == "held for approval"
    assert "eligible" not in payload
    assert "decision" not in payload
    assert payload["router"] == "tool_loop"
    assert client.n_calls == 2


def test_tool_loop_emits_decision_with_approve() -> None:
    client = ScriptedLoopClient(
        [
            LoopTurn(
                stop_reason="tool_use",
                content=[
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "screen_patient",
                        "input": {
                            "patient_id": "SYN-00032",
                            "protocol_id": "hf-sglt2",
                        },
                    }
                ],
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="screen_patient",
                        input={
                            "patient_id": "SYN-00032",
                            "protocol_id": "hf-sglt2",
                        },
                    )
                ],
            ),
            LoopTurn(stop_reason="end_turn", content=[], text="ok"),
        ]
    )
    payload = run_tool_loop(
        "Screen SYN-00032 on hf-sglt2",
        approve=True,
        client=client,
    )
    assert payload["result"]["decision"] in {"eligible", "ineligible"}
    assert "eligible" in payload["result"]


def test_execute_extract_and_evaluate_do_not_write_gold() -> None:
    before = GOLD_CSV.read_bytes()
    extracted = execute_tool(
        "extract_eligibility",
        {"protocol_id": "ckd-sglt2"},
        default_extractor="rule_based",
    )
    assert extracted["tool"] == "extract_eligibility"
    assert extracted["criteria"]["inclusion"]
    scored = execute_tool(
        "evaluate_batch",
        {
            "protocol_id": "ckd-sglt2",
            "split": "development",
            "max_patients": 8,
        },
        default_extractor="rule_based",
    )
    assert scored["tool"] == "evaluate_batch"
    assert scored["result"]["split"] == "development"
    assert scored["result"]["n"] == 8
    assert GOLD_CSV.read_bytes() == before


def test_redact_strips_decision() -> None:
    redacted = redact_screen_result(
        {
            "patient_id": "SYN-00001",
            "protocol_id": "hf-sglt2",
            "eligible": True,
            "decision": "eligible",
            "confidence": 0.93,
            "failed_criteria": [],
        }
    )
    assert "eligible" not in redacted
    assert redacted["status"] == "held for approval"
    gated = hold_for_approval(
        {
            "tool": "screen_patient",
            "protocol_id": "hf-sglt2",
            "extractor": "rule_based",
            "result": {
                "patient_id": "SYN-00001",
                "eligible": True,
                "decision": "eligible",
                "confidence": 0.93,
                "failed_criteria": [],
            },
        }
    )
    assert gated["status"] == "held for approval"
    assert "eligible" not in gated
