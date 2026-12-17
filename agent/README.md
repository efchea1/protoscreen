# Optional lightweight agent

Deferred until the LLM extraction path is wired.

Intended shape, matching the RAG automation agent's approval gate:

- Natural-language request → `extract_eligibility` / `screen_patient` / `evaluate_batch`
- A final enrolment recommendation is **not** emitted until `--approve` is passed
- No side effects without that flag

`cli.py` is a deterministic router over the same Python tools the MCP server
exposes, so it can be demoed offline. Replace the router with an LLM tool-calling
loop when Claude is available.
