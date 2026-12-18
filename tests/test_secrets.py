from __future__ import annotations

import pytest

from mcp_server.env import get_anthropic_api_key, get_openai_api_key
from mcp_server.llm_client import AnthropicLLMClient, OpenAILLMClient
from mcp_server.llm_extract import MissingAPIKeyError, extract_eligibility_llm


PROTOCOL = """STUDY: TOY-001
INCLUSION CRITERIA
1. Age 18 to 85 years at screening.
EXCLUSION CRITERIA
1. Body mass index (BMI) greater than or equal to 40 kg/m2.
"""


def test_client_does_not_store_or_print_a_key(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "super-secret-test-value")
    client = AnthropicLLMClient()
    assert "api_key" not in vars(client)
    assert "super-secret-test-value" not in repr(client)
    assert "super-secret-test-value" not in str(client)


def test_whitespace_key_is_treated_as_missing(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    assert get_anthropic_api_key() is None
    with pytest.raises(MissingAPIKeyError) as err:
        extract_eligibility_llm(PROTOCOL)
    message = str(err.value)
    assert "ANTHROPIC_API_KEY" in message
    assert "   " not in message


def test_missing_key_message_does_not_include_env_value(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError) as err:
        extract_eligibility_llm(PROTOCOL)
    assert "sk-" not in str(err.value).lower()


def test_openai_whitespace_key_is_missing(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert get_openai_api_key() is None
    monkeypatch.setenv("LLM2_PROVIDER", "openai")
    with pytest.raises(MissingAPIKeyError) as err:
        extract_eligibility_llm(PROTOCOL, extractor="llm2")
    assert "OPENAI_API_KEY" in str(err.value)
    assert "   " not in str(err.value)


def test_openai_client_repr_hides_key(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-secret")
    client = OpenAILLMClient()
    assert "sk-live-secret" not in repr(client)
    assert "api_key" not in vars(client)
