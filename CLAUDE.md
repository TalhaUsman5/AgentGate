# AgentGate

Open-source evaluation and regression-testing harness for LLM agents, plus a GitHub
Action that blocks merges on regressions. Full spec: `AgentGate.md`. Milestones: `PLAN.md`.

## Hard rules
- Python 3.12, managed with `uv`. MIT license.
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
uv run pytest -m "not ollama"    # tests that need no local model
uv run ruff check . && uv run ruff format --check .
uv run mypy src                  # strict on src/
uv run agentgate run --suite suites/toy --out results.json
uv run agentgate compare --results results.json --baseline baseline.json
uv run agentgate report --results results.json --baseline baseline.json --out comment.md
docker compose up -d phoenix     # tracing UI at http://localhost:6006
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
