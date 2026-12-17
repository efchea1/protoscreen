# Optional lightweight agent

`cli.py` is a deterministic router over the same Python tools the MCP
server exposes. A final enrolment recommendation is **not** emitted until
`--approve` is passed.

```bash
python agent/cli.py "extract hf-sglt2"
python agent/cli.py "extract hf-sglt2" --extractor llm   # needs ANTHROPIC_API_KEY
python agent/cli.py "screen SYN-03001 on hf-sglt2"
python agent/cli.py "screen SYN-03001 on hf-sglt2" --approve
```

`--extractor llm` uses the schema-constrained Anthropic path. Default is
still the offline rule-based extractor. Do not use the LLM extractor to
score the hold-out gold set until it has been prompt-tuned on development.

Still later: replace the regex router with a real tool-calling loop,
keeping the `--approve` gate.
