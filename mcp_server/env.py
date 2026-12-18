"""Load local environment variables from `.env` without overriding the process.

Pytest never loads `.env`, so a developer key cannot leak into tests or CI.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
_LOADED = False


class MissingAPIKeyError(RuntimeError):
    """A required LLM API key is not set or is empty."""


def load_env() -> None:
    """Load `.env` from the repo root once. No-op under pytest."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    load_dotenv(REPO_ROOT / ".env", override=False)


def get_anthropic_api_key() -> str | None:
    """Return the Anthropic key from the environment, or None.

    Never logs or returns a missing-key message that includes the value.
    """
    load_env()
    value = os.getenv("ANTHROPIC_API_KEY")
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def get_openai_api_key() -> str | None:
    """Return the OpenAI key from the environment, or None.

    Never logs or returns a missing-key message that includes the value.
    """
    load_env()
    value = os.getenv("OPENAI_API_KEY")
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
