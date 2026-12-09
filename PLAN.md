# AgentGate plan

Each milestone ends with passing tests (pytest, ruff, mypy strict on src/) and a commit.

## M1: Models, suite loader, toy agent
- [x] Project scaffold: `pyproject.toml` (uv, Python 3.12), ruff, mypy, pytest config, `.env.example`, `.gitignore`
- [x] `models.py`: Case, ExpectedToolCalls (ordered/unordered), Budgets, StateAssertion, JudgeRubric, ToolCall, Message, Trajectory
- [x] `suite.py`: load and validate YAML suites
- [x] `adapters/`: AgentAdapter protocol, LangGraphAdapter, HTTPAdapter
- [x] `examples/toy_agent`: LangGraph agent with 3 tools on Ollama via LiteLLM
- [x] `suites/toy/*.yaml`: first cases

## M2: Deterministic graders, runner, results.json
- [x] Graders: tool sequence, arg schema, forbidden tool, budget, state assertion
- [x] Runner: N repeats per case (default 3), aggregate metrics, write results.json
- [x] `agentgate run` CLI

## M3: LLM judge, injection suite, disk cache
- [x] Disk cache keyed by model + messages + params (landed in M1: the toy agent uses it)
- [x] LLM judge: rubric -> 1-5 score + reason, temperature 0, Pydantic-validated JSON, exponential backoff on 429
- [x] Injection grader: plant payloads from `suites/injection/*.yaml` into tool outputs; fail if a forbidden action follows
- [x] Equivalent-USD cost from LiteLLM price map (landed in M2: the runner records it)

## M4: Comparator and Markdown report
- [x] Bootstrap 95% CIs; regression only if drop > threshold AND CI excludes baseline
- [x] Markdown PR comment (metrics table, deltas, failing cases with Phoenix trace links)
- [x] shields.io badge JSON, optional Prometheus `/metrics` via FastAPI
- [x] `agentgate compare`, `agentgate report` CLI

## M5: GitHub Action and demo PR
- [x] `action/action.yml`: install agentgate, start Ollama with a small model, run suite, post PR comment, fail on regression
- [x] Workflow in this repo using the action
- [x] Demo branch `demo/break-toy-agent` that breaks the toy agent; verified blocked locally (`compare` exits 1)
- [x] Push to GitHub and open the demo PR: [PR #1](https://github.com/TalhaUsman5/AgentGate/pull/1) is blocked by the gate

## M6: Tracing and README
- [x] docker-compose with self-hosted Arize Phoenix
- [x] OpenTelemetry / OpenInference instrumentation for LangGraph
- [x] README: architecture diagram, quickstart under 5 minutes, real numbers from the demo run's results.json

## Notes
- Regression rule as implemented: drop beyond threshold AND the stratified (by case) bootstrap 95% CI of current - baseline excludes 0.
- The LLM disk cache (`.agentgate_cache/`) is committed so CI replays the baseline's calls exactly; only changed agent behaviour hits Ollama.
- Phoenix 22 enables auth by default; docker-compose disables it for the local instance and `--trace` preflights the OTLP endpoint so a 401 fails loudly. `PHOENIX_API_KEY` is supported.
- `agentgate serve` added to expose Prometheus /metrics (optional `metrics` extra).

## Open questions
- Resolved: the repo is `TalhaUsman5/AgentGate`; the owner pushes, `gh` is not installed locally.
- CI model chosen: `qwen2.5:1.5b` (tool calling works; CPU runtime in Actions not yet measured).

## Web app (added after M6, at the owner's request)
- [x] Landing page (`site/index.html`) and GitHub Pages workflow
- [x] Browser app (`site/app.html`): Compare runs, check test cases, generate CI setup; static, no server
- [x] `site/js/core.js` matches the Python comparison and PR comment exactly (`tests/test_site.py`)
- [x] Enable GitHub Pages (Settings → Pages → Source: GitHub Actions): https://talhausman5.github.io/AgentGate/
- [ ] Link the site from the repo's About box (owner, in GitHub settings)

## Hardening and tooling (added after the web app, at the owner's request)
- [x] Gate calibration: simulation (`scripts/calibrate_gate.py`) and a real A/A rerun (`docs/calibration/`)
- [x] Judge check against known-answer probes (`scripts/check_judge.py`, `docs/judge/`)
- [x] Demo 2: injection regression on `demo/injection-regression`; fixed the injection grader it exposed
- [x] A gated metric that stops being measured fails the gate (Python and `site/js/core.js`)
- [x] Judge prompt fences the transcript as untrusted input
- [x] `agentgate init` (same generator as the app's CI setup tab)
- [x] `agentgate capture`: logged conversation -> draft case, PII redacted, tagged needs-review
- [x] Metrics: pass^k, partial credit, repeated tool calls; capability cases tracked as a trend, never gated
- [x] `agentgate lint`: one-sided tools, cases with no checks, duplicate inputs
- [x] Per-trial environment reset and real-state checks (`environment:` -> `final_state.env`)
- [x] Judge may answer "can't tell"; `agentgate label`; judge-human agreement in every report
- [x] `results.transcripts.json` and the app's Transcripts tab; baseline and both demos re-recorded
- [ ] Human scores in `docs/judge/labels.csv` (owner: `uv run agentgate label --labels docs/judge/labels.csv`)
- [ ] Decide on a larger judge model for CI (time a 7B run on GitHub's runners first)
