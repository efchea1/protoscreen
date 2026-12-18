from __future__ import annotations

import pytest

from mcp_server.llm_client import parse_json_object
from mcp_server.llm_extract import (
    CitationMismatchError,
    ExtractedCriteria,
    LLMExtractionError,
    MissingAPIKeyError,
    extract_eligibility_llm,
    require_exact_span,
)
from mcp_server.schemas import EligibilityCriteria
from mcp_server.tools import extract_eligibility

PROTOCOL = """STUDY: TOY-001
Title: A toy heart-failure protocol.

INCLUSION CRITERIA
1. Age 18 to 85 years at screening.
2. Documented heart failure.

EXCLUSION CRITERIA
1. Body mass index (BMI) greater than or equal to 40 kg/m2.
"""

VALID_PAYLOAD = {
    "protocol_id": "TOY-001",
    "title": "A toy heart-failure protocol.",
    "inclusion": [
        {
            "id": "i1",
            "kind": "inclusion",
            "logic": "all",
            "predicates": [
                {"field": "age", "op": "ge", "value": 18, "value_max": None},
                {"field": "age", "op": "le", "value": 85, "value_max": None},
            ],
            "citation": "Age 18 to 85 years at screening.",
            "risk_flag": "age",
        },
        {
            "id": "i2",
            "kind": "inclusion",
            "logic": "all",
            "predicates": [{"field": "heart_failure", "op": "eq", "value": 1, "value_max": None}],
            "citation": "Documented heart failure.",
            "risk_flag": "heart_failure",
        },
    ],
    "exclusion": [
        {
            "id": "e1",
            "kind": "exclusion",
            "logic": "all",
            "predicates": [{"field": "bmi", "op": "ge", "value": 40, "value_max": None}],
            "citation": "Body mass index (BMI) greater than or equal to 40 kg/m2.",
            "risk_flag": "weight",
        }
    ],
    "risk_flags": ["age", "heart_failure", "weight"],
    "notes": [],
}


class MockLLMClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[tuple[str, str, type]] = []

    def complete_json(self, *, system: str, user: str, output_type: type) -> dict:
        self.calls.append((system, user, output_type))
        return self.payload


def test_mocked_llm_matches_schema_and_exact_citations() -> None:
    client = MockLLMClient(VALID_PAYLOAD)
    criteria = extract_eligibility_llm(PROTOCOL, protocol_id="toy", client=client)

    assert isinstance(criteria, EligibilityCriteria)
    assert criteria.extractor == "llm"
    assert criteria.protocol_id == "toy"
    assert len(criteria.inclusion) == 2
    assert len(criteria.exclusion) == 1
    for criterion in criteria.inclusion + criteria.exclusion:
        assert criterion.citation in PROTOCOL
    assert "age" in criteria.risk_flags
    assert client.calls and client.calls[0][2] is ExtractedCriteria


def test_tools_llm_path_uses_mocked_client(monkeypatch) -> None:
    client = MockLLMClient(VALID_PAYLOAD)
    monkeypatch.setattr("mcp_server.llm_extract.default_client", lambda: client)
    criteria = extract_eligibility(PROTOCOL, protocol_id="toy", extractor="llm")
    assert criteria.extractor == "llm"
    assert criteria.exclusion[0].citation in PROTOCOL


def test_paraphrased_citation_is_rejected() -> None:
    payload = {
        **VALID_PAYLOAD,
        "inclusion": [
            {
                **VALID_PAYLOAD["inclusion"][0],
                "citation": "Adults between eighteen and eighty-five years old.",
            }
        ],
        "exclusion": [],
    }
    with pytest.raises(CitationMismatchError, match="exact span"):
        extract_eligibility_llm(PROTOCOL, client=MockLLMClient(payload))


def test_stripped_citation_snaps_to_protocol_span() -> None:
    payload = {
        **VALID_PAYLOAD,
        "inclusion": [
            {
                **VALID_PAYLOAD["inclusion"][0],
                "citation": "  Age 18 to 85 years at screening.  ",
            }
        ],
        "exclusion": VALID_PAYLOAD["exclusion"],
    }
    criteria = extract_eligibility_llm(PROTOCOL, client=MockLLMClient(payload))
    assert criteria.inclusion[0].citation == "Age 18 to 85 years at screening."


def test_unsupported_field_is_rejected() -> None:
    payload = {
        **VALID_PAYLOAD,
        "inclusion": [
            {
                "id": "i1",
                "kind": "inclusion",
                "logic": "all",
                "predicates": [{"field": "nyha_class", "op": "le", "value": 2, "value_max": None}],
                "citation": "Documented heart failure.",
                "risk_flag": None,
            }
        ],
        "exclusion": [],
    }
    with pytest.raises(LLMExtractionError, match="nyha_class"):
        extract_eligibility_llm(PROTOCOL, client=MockLLMClient(payload))


def test_missing_api_key(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        extract_eligibility(PROTOCOL, extractor="llm")


def test_missing_openai_key_for_llm2(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM2_PROVIDER", "openai")
    with pytest.raises(MissingAPIKeyError) as err:
        extract_eligibility(PROTOCOL, extractor="llm2")
    assert "OPENAI_API_KEY" in str(err.value)


def test_require_exact_span() -> None:
    assert require_exact_span(PROTOCOL, "Documented heart failure.") == "Documented heart failure."
    with pytest.raises(CitationMismatchError):
        require_exact_span(PROTOCOL, "history of CHF")


def test_parse_fenced_json() -> None:
    payload = parse_json_object("```json\n{\"protocol_id\": \"TOY-001\"}\n```")
    assert payload["protocol_id"] == "TOY-001"
