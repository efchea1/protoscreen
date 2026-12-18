"""LLM client abstraction for eligibility extraction.

Anthropic is the default implementation. A test, or a later OpenAI / Azure
client, only has to provide `complete_json`.

The API key is read from the environment at call time and is never stored
on the client object or written to logs.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol

from pydantic import BaseModel

from mcp_server.env import MissingAPIKeyError, get_anthropic_api_key, get_openai_api_key

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
DEFAULT_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
DEFAULT_LLM2_PROVIDER = os.getenv("LLM2_PROVIDER", "openai")


class LLMClient(Protocol):
    def complete_json(
        self,
        *,
        system: str,
        user: str,
        output_type: type[BaseModel],
    ) -> dict[str, Any]:
        """Return a JSON object matching `output_type`."""


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, including the fenced-```json shape models often wrap."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output")
    payload = json.loads(cleaned[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Model output JSON must be an object")
    return payload


class AnthropicLLMClient:
    """Anthropic Messages API with structured `output_format`."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL

    def __repr__(self) -> str:
        return f"AnthropicLLMClient(model={self.model!r})"

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        output_type: type[BaseModel],
    ) -> dict[str, Any]:
        from anthropic import Anthropic

        api_key = get_anthropic_api_key()
        if not api_key:
            raise MissingAPIKeyError(
                "LLM extraction requires ANTHROPIC_API_KEY. "
                "Put the key in a local .env file (never commit it) or export "
                "it in the shell. The rule-based extractor remains the default "
                "(extractor='rule_based')."
            )
        client = Anthropic(api_key=api_key)
        try:
            message = client.messages.parse(
                model=self.model,
                max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=output_type,
            )
        except Exception as exc:
            # Re-raise without the original message: SDK errors can include
            # request metadata. Never interpolate the API key.
            raise RuntimeError(
                f"Anthropic request failed ({type(exc).__name__}). "
                "Check ANTHROPIC_API_KEY and network access. The key is not logged."
            ) from None

        parsed = message.parsed_output
        if isinstance(parsed, BaseModel):
            return parsed.model_dump()
        if isinstance(parsed, dict):
            return parsed

        # Fallback: models sometimes wrap JSON in fences even when asked not to.
        chunks = []
        for block in getattr(message, "content", []) or []:
            text = getattr(block, "text", None)
            if text:
                chunks.append(text)
        if not chunks:
            raise ValueError("Anthropic returned no parsed JSON and no text blocks")
        return parse_json_object("\n".join(chunks))


class OpenAILLMClient:
    """OpenAI Chat Completions API returning a JSON object. Optional llm2 path."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL

    def __repr__(self) -> str:
        return f"OpenAILLMClient(model={self.model!r})"

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        output_type: type[BaseModel],
    ) -> dict[str, Any]:
        from openai import OpenAI

        api_key = get_openai_api_key()
        if not api_key:
            raise MissingAPIKeyError(
                "LLM2 extraction requires OPENAI_API_KEY. "
                "Put the key in a local .env file (never commit it) or export "
                "it in the shell. The rule-based extractor remains the default "
                "(extractor='rule_based'). First-LLM (extractor='llm') still "
                "uses ANTHROPIC_API_KEY."
            )
        client = OpenAI(api_key=api_key)
        try:
            response = client.chat.completions.create(
                model=self.model,
                max_tokens=4096,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            system
                            + "\n\nRespond with a single JSON object only. "
                            "No markdown fences."
                        ),
                    },
                    {"role": "user", "content": user},
                ],
            )
        except Exception as exc:
            raise RuntimeError(
                f"OpenAI request failed ({type(exc).__name__}). "
                "Check OPENAI_API_KEY and network access. The key is not logged."
            ) from None

        text = ""
        choices = getattr(response, "choices", None) or []
        if choices:
            message = getattr(choices[0], "message", None)
            text = getattr(message, "content", None) or ""
        if not text.strip():
            raise ValueError("OpenAI returned no JSON text")
        payload = parse_json_object(text)
        return output_type.model_validate(payload).model_dump()
