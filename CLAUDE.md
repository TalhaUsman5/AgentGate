# AgentGate

Open-source evaluation and regression-testing harness for LLM agents, plus a GitHub
Action that blocks merges on regressions. Full spec: `AgentGate.md`. Milestones: `PLAN.md`.

## Hard rules
- Python 3.12, managed with `uv`. No license file (removed at the owner's request).
- Free, no-billing providers only: Ollama (default), Groq free plan, Gemini free tier, all via LiteLLM.
- Never hard-code API keys; read from `.env` (see `.env.example`). `.env` is git-ignored.
- Every test and example defaults to Ollama (`http://localhost:11434/v1`) so CI needs no keys.
  Unit tests must not need a running Ollama: use the disk cache or fakes.
- Every LLM call goes through the disk cache (key = model + messages + params).
- Never invent benchmark numbers in docs. Numbers come only from `results.json` produced by real runs.
- Ask the user before changing scope.

## Commands
```
uv sync                          # install deps (incl. dev group)
uv run pytest                    # tests
uv run pytest -m "not ollama and not phoenix"   # no services needed (what CI runs)
uv run pytest -m ollama          # needs Ollama + qwen2.5:1.5b
uv run pytest -m phoenix         # needs docker compose up -d phoenix
uv run ruff check . && uv run ruff format --check .
uv run mypy src                  # strict on src/
uv run agentgate run [--trace] [--no-cache]   # reads agentgate.yaml -> results.json
uv run agentgate compare         # vs baseline/results.json, exit 1 on regression
uv run agentgate report --baseline baseline/results.json   # -> comment.md
uv run agentgate serve           # Prometheus /metrics on :9108
docker compose up -d phoenix     # tracing UI at http://localhost:6006 (auth off, local only)
```

## Layout
```
src/agentgate/
  models.py        Pydantic: Case, Trajectory, ToolCall, GradeResult, RunResult, ...
  suite.py         YAML suite loader (suites/**/*.yaml -> list[Case])
  adapters/        AgentAdapter protocol: run(case: Case) -> Trajectory
                   LangGraphAdapter, HTTPAdapter
  graders/         deterministic (tool_sequence, arg_schema, forbidden_tool, budget,
                   state_assertion), llm_judge, injection
  llm/             LiteLLM wrapper + disk cache
  runner.py        runs each case N times (default 3), writes results.json
  compare/         bootstrap 95% CIs vs baseline; regression = drop > threshold AND CI excludes baseline
  report/          Markdown PR comment, shields.io badge JSON, optional Prometheus /metrics (FastAPI)
  cost.py          tokens x LiteLLM price map, labelled "equivalent USD"
  tracing.py       OpenTelemetry / OpenInference -> Phoenix
  cli.py           Typer: agentgate run | compare | report
suites/            YAML cases; suites/injection/*.yaml holds injection payloads
examples/toy_agent LangGraph agent with 3 tools
action/action.yml  composite GitHub Action
tests/             mirrors src/
```

## Conventions
- Small, fully typed functions; `mypy --strict` on `src/`. Pydantic v2 models for all data crossing boundaries.
- Write tests before or with each module. Tests that need a live Ollama are marked `@pytest.mark.ollama`.
- Graders are pure functions of (Case, Trajectory) -> GradeResult; no I/O except the LLM judge (cached).
- Randomness (bootstrap) takes an explicit seed for reproducibility.
- Each milestone ends with green `pytest`, `ruff`, `mypy`, and a commit.
- `.agentgate_cache/` is committed on purpose: CI replays the baseline's LLM calls. When
  regenerating `baseline/results.json`, commit the new cache entries with it.
- README numbers must be traceable to committed results files (`baseline/`, `docs/demo/`).
