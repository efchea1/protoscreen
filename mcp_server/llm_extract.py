"""LLM extraction path.

Turns protocol eligibility text into `EligibilityCriteria` via a schema-
constrained model call. Citations are snapped to exact spans of the input
text; a citation that cannot be found in the protocol is rejected.

The rule-based extractor remains the default. This path is selected with
`extractor='llm'` on the MCP tool or `python agent/cli.py --extractor llm`.

Tune on the development split first, then score hold-out once
(`evaluation/score_llm_holdout.py`). Do not relabel gold.
"""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, Field

from mcp_server.env import MissingAPIKeyError, get_anthropic_api_key, get_openai_api_key
from mcp_server.extractor import _risk_flag
from mcp_server.llm_client import (
    AnthropicLLMClient,
    DEFAULT_LLM2_PROVIDER,
    DEFAULT_OPENAI_MODEL,
    LLMClient,
    OpenAILLMClient,
)
from mcp_server.schemas import (
    CONDITION_FIELDS,
    NUMERIC_FIELDS,
    Criterion,
    EligibilityCriteria,
    Predicate,
)

ALLOWED_FIELDS = set(NUMERIC_FIELDS + CONDITION_FIELDS)

SYSTEM_PROMPT = """You extract clinical-trial eligibility rules from protocol text.

Return only structured criteria that map onto these patient fields:
age, bmi, egfr, hba1c, obesity, diabetes, hypertension, ckd, prior_mi,
heart_failure, copd, prior_stroke.

Rules:
- Copy each citation as a verbatim substring of the protocol text. Do not
  paraphrase. Do not add words. Do not omit characters from the span.
- eGFR (kidney lab) is not EGFR (a gene). Ignore EGFR-mutation language.
- Inclusion items go in inclusion; exclusion items go in exclusion.
- Use logic="any" only when the source sentence is a true OR (for example
  diabetes OR eGFR < 45). Otherwise logic="all".
- Comparisons: ge, gt, le, lt, eq, ne, between. For between, set value and
  value_max.
- Condition flags (heart_failure, diabetes, ckd, ...) use op="eq" and value=1
  when the protocol requires that the condition is present.
- If a line gives an eGFR numeric range, that range is the kidney rule; do
  not also require the binary ckd flag on the same criterion.
- If a line is only an HbA1c threshold, do not also require the diabetes flag.
- Skip preamble, titles, and "not for clinical use" disclaimers.
- protocol_id: use the STUDY id if present, else "unknown".
"""


class ExtractedCriteria(BaseModel):
    """LLM-facing schema. `extractor` is stamped after validation, not by the model."""

    protocol_id: str
    title: str | None = None
    inclusion: list[Criterion] = Field(default_factory=list)
    exclusion: list[Criterion] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LLMExtractionError(RuntimeError):
    """Base error for the LLM extraction path."""


class CitationMismatchError(LLMExtractionError):
    """A criterion citation is not an exact span of the protocol text."""


# Kept so older tests / docs that name the stub error still import.
LLMExtractionNotWired = MissingAPIKeyError


def require_exact_span(protocol_text: str, citation: str) -> str:
    """Return a citation that occurs verbatim in `protocol_text`.

    Prefer the model's string if it is already a span. Otherwise accept a
    stripped copy that still occurs in the protocol, so leading/trailing
    whitespace does not fail a true quote.
    """
    if citation in protocol_text:
        return citation
    stripped = citation.strip()
    if stripped and stripped in protocol_text:
        return stripped
    raise CitationMismatchError(
        f"Citation is not an exact span of the protocol text: {citation!r}"
    )


def _validate_predicate(predicate: Predicate) -> None:
    if predicate.field not in ALLOWED_FIELDS:
        raise LLMExtractionError(
            f"Unsupported patient field {predicate.field!r}. "
            f"Allowed: {sorted(ALLOWED_FIELDS)}"
        )


def _stamp_criterion(protocol_text: str, criterion: Criterion) -> Criterion:
    if not criterion.predicates:
        raise LLMExtractionError(f"Criterion {criterion.id!r} has no predicates")
    for predicate in criterion.predicates:
        _validate_predicate(predicate)
    citation = require_exact_span(protocol_text, criterion.citation)
    risk = criterion.risk_flag or _risk_flag(criterion.predicates)
    return criterion.model_copy(update={"citation": citation, "risk_flag": risk})


def default_client() -> LLMClient:
    if not get_anthropic_api_key():
        raise MissingAPIKeyError(
            "LLM extraction requires ANTHROPIC_API_KEY. "
            "Put the key in a local .env file at the project root "
            "(never commit it) or export it in the shell. "
            "The rule-based extractor remains the default "
            "(extractor='rule_based')."
        )
    model = os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-4-5"
    return AnthropicLLMClient(model=model)


def llm2_provider() -> str:
    return (os.getenv("LLM2_PROVIDER") or DEFAULT_LLM2_PROVIDER).strip().lower()


def default_llm2_client() -> LLMClient:
    """Second-model client. Default OpenAI; Anthropic model 2 is opt-in."""
    provider = llm2_provider()
    if provider in {"openai", "gpt"}:
        if not get_openai_api_key():
            raise MissingAPIKeyError(
                "LLM2 extraction requires OPENAI_API_KEY. "
                "Put the key in a local .env file at the project root "
                "(never commit it) or export it in the shell. "
                "Set LLM2_PROVIDER=anthropic and ANTHROPIC_MODEL_2 to use a "
                "second Anthropic model instead. Rule-based remains default."
            )
        model = os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        return OpenAILLMClient(model=model)
    if provider in {"anthropic", "claude"}:
        if not get_anthropic_api_key():
            raise MissingAPIKeyError(
                "LLM2 with LLM2_PROVIDER=anthropic requires ANTHROPIC_API_KEY. "
                "Set ANTHROPIC_MODEL_2 to a model other than the first LLM."
            )
        model = os.getenv("ANTHROPIC_MODEL_2") or "claude-haiku-4-5"
        return AnthropicLLMClient(model=model)
    raise ValueError("LLM2_PROVIDER must be 'openai' or 'anthropic'")


def extract_eligibility_llm(
    protocol_text: str,
    protocol_id: str | None = None,
    client: LLMClient | None = None,
    extractor: str = "llm",
) -> EligibilityCriteria:
    """Protocol text → EligibilityCriteria via a schema-constrained LLM call."""
    if extractor not in {"llm", "llm2"}:
        raise ValueError("extractor must be 'llm' or 'llm2'")
    if len(protocol_text.strip()) < 20:
        raise LLMExtractionError("protocol_text is too short to extract")

    llm = client or (default_llm2_client() if extractor == "llm2" else default_client())
    user = (
        "Extract structured inclusion and exclusion criteria from this protocol.\n\n"
        f"{protocol_text}"
    )
    raw: dict[str, Any] = llm.complete_json(
        system=SYSTEM_PROMPT,
        user=user,
        output_type=ExtractedCriteria,
    )
    draft = ExtractedCriteria.model_validate(raw)

    inclusion = [_stamp_criterion(protocol_text, item) for item in draft.inclusion]
    exclusion = [_stamp_criterion(protocol_text, item) for item in draft.exclusion]

    flags: list[str] = []
    for criterion in inclusion + exclusion:
        if criterion.risk_flag and criterion.risk_flag not in flags:
            flags.append(criterion.risk_flag)

    notes = list(draft.notes)
    if not inclusion:
        notes.append("No inclusion criteria were returned by the LLM.")
    if not exclusion:
        notes.append("No exclusion criteria were returned by the LLM.")

    return EligibilityCriteria(
        protocol_id=protocol_id or draft.protocol_id or "unknown",
        title=draft.title,
        inclusion=inclusion,
        exclusion=exclusion,
        risk_flags=flags,
        extractor=extractor,
        notes=notes,
    )
