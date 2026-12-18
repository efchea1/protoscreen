# Optional lightweight agent

`cli.py` sits on the same Python tools the MCP server exposes
(`extract_eligibility`, `screen_patient`, `evaluate_batch`).

- **Default:** offline dispatcher. No API key. Rule-based extractor.
- **`--agent`:** Anthropic tool-calling loop over those three tools.
  Requires `ANTHROPIC_API_KEY`. Rule-based extraction is still the default
  inside the loop unless you pass `--extractor llm`.
- A final enrolment recommendation is **not** emitted until `--approve`.

```bash
python agent/cli.py "extract hf-sglt2"
python agent/cli.py "extract hf-sglt2" --extractor llm   # needs ANTHROPIC_API_KEY
python agent/cli.py "screen SYN-03001 on hf-sglt2"
python agent/cli.py "screen SYN-03001 on hf-sglt2" --approve
python agent/cli.py "screen SYN-00032 on hf-sglt2" --agent
python agent/cli.py "screen SYN-00032 on hf-sglt2" --agent --approve
```

The loop never writes gold labels. Prefer `evaluate_batch` on
`split=development`; the frozen hold-out evaluation is already committed.
