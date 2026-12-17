"""The old stub error name remains as an alias of MissingAPIKeyError."""

from mcp_server.llm_extract import LLMExtractionNotWired, MissingAPIKeyError


def test_legacy_error_name_is_missing_key() -> None:
    assert LLMExtractionNotWired is MissingAPIKeyError
