"""Anthropic tool-calling loop over ProtoScreen MCP tools.

Optional (`python agent/cli.py --agent`). The offline CLI still dispatches
the same three tools without a model. The API key is read at call time and
never stored on the client object.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from mcp_server.cohort import load_gold, load_patients
from mcp_server.env import MissingAPIKeyError, get_anthropic_api_key
from mcp_server.llm_client import DEFAULT_MODEL
from mcp_server.paths import PROTOCOL_FILES, load_protocol_text
from mcp_server.schemas import PatientProfile
from mcp_server.tools import evaluate_batch, extract_eligibility, extract_protocol, screen_one

PROTOCOL_IDS = list(PROTOCOL_FILES)

SYSTEM_PROMPT = """You are the ProtoScreen CLI agent.

All patient data are synthetic. Not for clinical use. Never invent a patient.
Use only these tools: extract_eligibility, screen_patient, evaluate_batch.

Rules:
- Default extractor is rule_based (offline). Use llm only if the user asks.
- protocol_id is hf-sglt2, ckd-sglt2, or t2d-sglt2.
- Do not rewrite gold labels. Do not claim a new hold-out evaluation contract.
- evaluate_batch split=development unless the user explicitly asks for holdout.
- After tools run, summarize the structured tool result. The CLI, not you,
  decides whether a final eligible/ineligible recommendation is printed.
"""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "extract_eligibility",
        "description": (
            "Extract structured inclusion/exclusion criteria from a bundled "
            "protocol (or provided protocol text). Default extractor is rule_based."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "protocol_id": {
                    "type": "string",
                    "enum": PROTOCOL_IDS,
                },
                "extractor": {
                    "type": "string",
                    "enum": ["rule_based", "llm", "llm2"],
                    "description": "rule_based (default, offline) or llm.",
                },
                "protocol_text": {
                    "type": "string",
                    "description": "Optional raw protocol text. If omitted, the bundled file is used.",
                },
            },
            "required": ["protocol_id"],
        },
    },
    {
        "name": "screen_patient",
        "description": (
            "Screen one synthetic patient (SYN-#####) on a protocol. "
            "Loads the patient and extracts criteria, then applies the screener."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "patient_id": {
                    "type": "string",
                    "description": "Synthetic id, e.g. SYN-00032 or SYN-03001.",
                },
                "protocol_id": {
                    "type": "string",
                    "enum": PROTOCOL_IDS,
                },
                "mode": {
                    "type": "string",
                    "enum": ["precise", "template"],
                },
                "extractor": {
                    "type": "string",
                    "enum": ["rule_based", "llm", "llm2"],
                },
            },
            "required": ["patient_id", "protocol_id"],
        },
    },
    {
        "name": "evaluate_batch",
        "description": (
            "Score a synthetic cohort slice. Prefer split=development. "
            "split=holdout reads the frozen gold set and must not rewrite it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "protocol_id": {
                    "type": "string",
                    "enum": PROTOCOL_IDS,
                },
                "mode": {
                    "type": "string",
                    "enum": ["precise", "template"],
                },
                "split": {
                    "type": "string",
                    "enum": ["development", "holdout"],
                },
                "max_patients": {"type": "integer", "minimum": 1},
                "extractor": {
                    "type": "string",
                    "enum": ["rule_based", "llm", "llm2"],
                },
            },
            "required": ["protocol_id"],
        },
    },
]


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LoopTurn:
    stop_reason: str
    content: list[dict[str, Any]]
    tool_calls: list[ToolCall] = field(default_factory=list)
    text: str = ""


class ToolLoopClient(Protocol):
    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LoopTurn:
        """One model turn. May request tools or end."""


class AnthropicToolLoopClient:
    """Anthropic Messages tool-use. Key is read at call time, never stored."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or DEFAULT_MODEL

    def __repr__(self) -> str:
        return f"AnthropicToolLoopClient(model={self.model!r})"

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LoopTurn:
        from anthropic import Anthropic

        api_key = get_anthropic_api_key()
        if not api_key:
            raise MissingAPIKeyError(
                "The --agent tool-calling loop requires ANTHROPIC_API_KEY. "
                "Put the key in a local .env (never commit it). "
                "The default CLI path stays offline (no --agent)."
            )
        client = Anthropic(api_key=api_key)
        try:
            message = client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=system,
                messages=messages,
                tools=tools,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Anthropic tool-use request failed ({type(exc).__name__}). "
                "Check ANTHROPIC_API_KEY and network access. The key is not logged."
            ) from None

        tool_calls: list[ToolCall] = []
        content_out: list[dict[str, Any]] = []
        texts: list[str] = []
        for block in message.content:
            btype = getattr(block, "type", None)
            if btype == "tool_use":
                tool_input = dict(getattr(block, "input", None) or {})
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, input=tool_input)
                )
                content_out.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": tool_input,
                    }
                )
            elif btype == "text":
                texts.append(block.text)
                content_out.append({"type": "text", "text": block.text})
        stop = getattr(message, "stop_reason", None) or "end_turn"
        if tool_calls:
            stop = "tool_use"
        return LoopTurn(
            stop_reason=stop,
            content=content_out,
            tool_calls=tool_calls,
            text="\n".join(texts),
        )


def load_patient(patient_id: str) -> PatientProfile:
    pid = patient_id.strip().upper()
    for loader in (load_gold, load_patients):
        try:
            df = loader()
        except FileNotFoundError:
            continue
        hit = df[df["patient_id"] == pid]
        if len(hit):
            return PatientProfile.model_validate(hit.iloc[0].to_dict())
    raise ValueError(f"Unknown patient_id {pid}")


def redact_screen_result(result: dict[str, Any]) -> dict[str, Any]:
    """Strip the eligibility decision until --approve is set."""
    return {
        "patient_id": result.get("patient_id"),
        "protocol_id": result.get("protocol_id"),
        "confidence": result.get("confidence"),
        "failed_criteria": result.get("failed_criteria"),
        "status": "held for approval",
    }


def hold_for_approval(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("tool") != "screen_patient":
        return payload
    result = payload.get("result") or {}
    return {
        "tool": "screen_patient",
        "protocol_id": payload.get("protocol_id"),
        "patient_id": result.get("patient_id"),
        "confidence": result.get("confidence"),
        "failed_criteria": result.get("failed_criteria"),
        "extractor": payload.get("extractor"),
        "status": "held for approval",
        "router": payload.get("router"),
    }


def _default_extractor(args: dict[str, Any], fallback: str) -> str:
    value = args.get("extractor") or fallback
    if value not in {"rule_based", "llm", "llm2"}:
        raise ValueError("extractor must be 'rule_based', 'llm', or 'llm2'")
    return value


def execute_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    default_extractor: str = "rule_based",
) -> dict[str, Any]:
    """Run one of the three ProtoScreen tools. Never writes the gold CSV."""
    args = dict(arguments or {})
    extractor = _default_extractor(args, default_extractor)

    if name == "extract_eligibility":
        protocol_id = args.get("protocol_id")
        if protocol_id not in PROTOCOL_FILES:
            raise ValueError(
                "protocol_id must be hf-sglt2, ckd-sglt2, or t2d-sglt2"
            )
        text = args.get("protocol_text")
        if text:
            criteria = extract_eligibility(
                str(text), protocol_id=protocol_id, extractor=extractor
            )
        else:
            criteria = extract_protocol(protocol_id, extractor=extractor)
        return {
            "tool": "extract_eligibility",
            "extractor": criteria.extractor,
            "protocol_id": protocol_id,
            "criteria": criteria.model_dump(),
        }

    if name == "screen_patient":
        protocol_id = args.get("protocol_id")
        patient_id = args.get("patient_id")
        if protocol_id not in PROTOCOL_FILES:
            raise ValueError(
                "protocol_id must be hf-sglt2, ckd-sglt2, or t2d-sglt2"
            )
        if not patient_id:
            raise ValueError("patient_id is required")
        mode = args.get("mode") or "precise"
        if mode not in {"precise", "template"}:
            raise ValueError("mode must be precise or template")
        patient = load_patient(str(patient_id))
        criteria = extract_protocol(protocol_id, extractor=extractor)
        result = screen_one(patient, criteria, mode=mode)
        return {
            "tool": "screen_patient",
            "protocol_id": protocol_id,
            "extractor": extractor,
            "mode": mode,
            "result": result.model_dump(),
        }

    if name == "evaluate_batch":
        protocol_id = args.get("protocol_id")
        if protocol_id not in PROTOCOL_FILES:
            raise ValueError(
                "protocol_id must be hf-sglt2, ckd-sglt2, or t2d-sglt2"
            )
        mode = args.get("mode") or "precise"
        split = args.get("split") or "development"
        max_patients = args.get("max_patients")
        result = evaluate_batch(
            protocol_id=protocol_id,
            mode=mode,
            split=split,
            max_patients=max_patients,
            extractor=extractor,
        )
        return {
            "tool": "evaluate_batch",
            "result": result,
        }

    raise ValueError(f"Unknown tool {name!r}")


def run_tool_loop(
    query: str,
    *,
    extractor: str = "rule_based",
    approve: bool = False,
    client: ToolLoopClient | None = None,
    max_turns: int = 6,
) -> dict[str, Any]:
    """Run extract / screen / evaluate via the model. Offline default is not this path."""
    if client is None:
        client = AnthropicToolLoopClient()
    messages: list[dict[str, Any]] = [{"role": "user", "content": query}]
    last_payload: dict[str, Any] | None = None
    trace: list[dict[str, Any]] = []

    for _ in range(max_turns):
        turn = client.complete(
            system=SYSTEM_PROMPT,
            messages=messages,
            tools=TOOL_SCHEMAS,
        )
        if not turn.tool_calls or turn.stop_reason != "tool_use":
            payload = last_payload or {
                "tool": "assistant",
                "text": turn.text,
            }
            payload = dict(payload)
            payload["router"] = "tool_loop"
            payload["trace"] = trace
            if payload.get("tool") == "screen_patient" and not approve:
                return hold_for_approval(payload)
            return payload

        messages.append({"role": "assistant", "content": turn.content})
        result_blocks: list[dict[str, Any]] = []
        for call in turn.tool_calls:
            trace.append({"name": call.name, "input": call.input})
            try:
                payload = execute_tool(
                    call.name, call.input, default_extractor=extractor
                )
            except Exception as exc:
                payload = {"tool": call.name, "error": str(exc)}
            last_payload = payload
            for_model = payload
            if payload.get("tool") == "screen_patient" and not approve:
                for_model = dict(payload)
                for_model["result"] = redact_screen_result(payload.get("result") or {})
            result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": json.dumps(for_model, default=str),
                }
            )
        messages.append({"role": "user", "content": result_blocks})

    raise RuntimeError(f"Tool loop exceeded {max_turns} turns")
