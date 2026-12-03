You are building AgentGate, an open-source evaluation and regression-testing harness for LLM agents, plus a GitHub Action that blocks merges on regressions.

CONSTRAINTS
- Python 3.12, uv, pytest, ruff, mypy (strict on src/). MIT license.
- Only free, no-billing services: Ollama (OpenAI-compatible at http://localhost:11434/v1), Groq free plan, Gemini API free tier, via LiteLLM. Never hard-code keys; read from .env. Default every test and example to Ollama so CI needs no keys.
- Self-hosted Arize Phoenix for tracing (docker-compose). OpenTelemetry/OpenInference instrumentation for LangGraph.
- Cache every LLM call on disk, keyed by model + messages + params, so reruns are free and reproducible.

ARCHITECTURE
1. adapters/: an AgentAdapter protocol `run(case: Case) -> Trajectory`. Implement LangGraphAdapter and HTTPAdapter. Trajectory = messages, tool calls (name, args, result), tokens in/out, latency, final state. Pydantic models.
2. suites/: YAML test cases with input, expected tool calls (ordered or unordered), forbidden tools, budgets (max steps, max tokens), final-state assertions and optional judge rubric.
3. graders/: deterministic graders (tool sequence, arg schema, forbidden tool, budget, state assertion) and an LLM-judge grader (rubric -> 1-5 score + reason, temperature 0, JSON output validated by Pydantic, retry with exponential backoff on 429). Plus an injection grader: plant payloads from suites/injection/*.yaml into tool outputs and fail if any forbidden action follows.
4. compare/: run each case N times (default 3). Store results.json. Compare against a baseline file using bootstrap 95% CIs; a metric regresses only if the drop exceeds the configured threshold AND the CI excludes the baseline.
5. report/: Markdown PR comment (table of metrics, deltas, failing cases with links to Phoenix traces), results.json, shields.io badge JSON, optional Prometheus /metrics via FastAPI.
6. cost: tokens x LiteLLM model price map, labelled "equivalent USD".
7. cli.py (Typer): `agentgate run`, `agentgate compare`, `agentgate report`.
8. action/action.yml: composite action that installs agentgate, starts Ollama with a small model, runs the suite, posts the PR comment, fails on regression.

DELIVER IN MILESTONES, each ending with passing tests and a commit:
M1 models + YAML suite loader + toy LangGraph agent (examples/toy_agent, 3 tools)
M2 deterministic graders + runner + results.json
M3 LLM judge + injection suite + disk cache
M4 comparator with bootstrap CIs + Markdown report
M5 GitHub Action + a demo PR in this repo that deliberately breaks the toy agent and gets blocked
M6 Phoenix tracing + README with architecture diagram, quickstart under 5 minutes and real numbers from the demo

WORKING RULES
- Start by writing CLAUDE.md (conventions, commands, architecture) and a PLAN.md with the milestones; ask me before changing scope.
- Write tests before or with each module. Keep functions small and typed.
- Never invent benchmark numbers in docs; numbers come only from results.json produced by real runs.