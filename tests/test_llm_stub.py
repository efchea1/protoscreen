import pytest

from mcp_server.llm_extract import LLMExtractionNotWired, extract_eligibility_llm
from mcp_server.tools import extract_eligibility


def test_llm_extractor_refuses_without_wiring(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMExtractionNotWired):
        extract_eligibility("INCLUSION CRITERIA\n1. Age 18 to 85 years.\n", extractor="llm")


def test_stub_raises_even_with_key(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with pytest.raises(LLMExtractionNotWired):
        extract_eligibility_llm("INCLUSION CRITERIA\n1. Age 18 to 85 years.\n")
