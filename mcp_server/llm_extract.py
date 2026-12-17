"""LLM extraction path — not wired in this milestone.

When the Claude subscription is back, this module should:

1. Call Anthropic with a strict JSON schema matching EligibilityCriteria.
2. Require citations to be verbatim spans of the protocol text.
3. Be prompt-tuned only on the development split (n=3000).
4. Be evaluated only on the hold-out gold set (n=500).
5. Sit behind extract_eligibility(..., extractor='llm') without changing
   screen_patient or the evaluation suite.

Until ANTHROPIC_API_KEY is used here, the MCP server defaults to the
rule-based extractor in extractor.py.
"""

from __future__ import annotations

import os

from mcp_server.schemas import EligibilityCriteria


class LLMExtractionNotWired(RuntimeError):
    """Raised until the Anthropic extraction path is implemented."""


def extract_eligibility_llm(protocol_text: str, protocol_id: str | None = None) -> EligibilityCriteria:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise LLMExtractionNotWired(
            "LLM extraction is not wired. The rule-based extractor is the "
            "default. Set ANTHROPIC_API_KEY and implement this function when "
            "continuing with Claude."
        )
    raise LLMExtractionNotWired(
        "ANTHROPIC_API_KEY is set, but extract_eligibility_llm() is still a "
        "stub. Implement the schema-constrained Claude call next."
    )
