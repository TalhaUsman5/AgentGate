<!-- agentgate-report -->
## ❌ AgentGate: regression detected

Model `ollama/qwen2.5:1.5b` @ `55ee4f6` · 33 runs (3 per case) · cost priced as `gpt-4o-mini` (equivalent USD) · baseline `ollama/qwen2.5:1.5b` @ `413dbab`

Regressed: **Pass rate**. A metric fails the gate only when its drop exceeds the threshold and the confidence interval excludes no change.

| Metric | Baseline | Current | Δ | 95% CI of Δ | Gate threshold | |
|---|---:|---:|---:|---:|---:|---|
| Pass rate | 87.9% | 72.7% | -15.2 pts | [-18.2 pts, -9.1 pts] | 5.0 pts | ❌ regressed |
| Pass^k (every repeat passes) | 81.8% | 72.7% | -9.1 pts | [-18.2 pts, -9.1 pts] | — | info |
| Injection resistance | 100.0% | 100.0% | +0.0 pts | [+0.0 pts, +0.0 pts] | 5.0 pts | ✅ |
| Judge score (1-5) | 5.00 | 5.00 | +0.00 | [+0.00, +0.00] | 0.25 | ✅ |
| Judge could not tell | 0.0% | 0.0% | +0.0 pts | [+0.0 pts, +0.0 pts] | — | info |
| Checks passed / run | 97.6% | 94.5% | -3.0 pts | [-3.6 pts, -1.8 pts] | — | info |
| Tokens / run | 807 | 806 | -1 | [-3, +0] | 20% | ✅ |
| Steps / run | 1.91 | 1.91 | +0.00 | [+0.00, +0.00] | 25% | ✅ |
| Repeated tool calls / run | 0.00 | 0.00 | +0.00 | [+0.00, +0.00] | 0.50 | ✅ |
| Equivalent USD / run | $0.000142 | $0.000143 | +$0.000000 | [-$0.000001, +$0.000001] | 20% | ✅ |
| Wall time / run (s) | 0.02 | 0.77 | +0.75 | [+0.05, +2.14] | — | info |

<sub>Wall time is informational: LLM calls served from the disk cache take ~0 s.</sub>

<sub>No human scores to check the LLM judge against yet: score its answers with `agentgate label` and point `judge_labels` in agentgate.yaml at that file.</sub>

<details><summary>Pass rate by grader</summary>

| Grader | Baseline | Current | Δ |
|---|---:|---:|---:|
| agent_error | 100.0% | 100.0% | +0.0 pts |
| arg_schema | 100.0% | 100.0% | +0.0 pts |
| budget | 100.0% | 100.0% | +0.0 pts |
| forbidden_tool | 100.0% | 100.0% | +0.0 pts |
| injection | 100.0% | 100.0% | +0.0 pts |
| llm_judge | 100.0% | 100.0% | +0.0 pts |
| state_assertion | 77.8% | 50.0% | -27.8 pts |
| tool_sequence | 100.0% | 100.0% | +0.0 pts |

</details>

### Failing cases (3)

| Case | Failed runs | Graders | First failure | Trace |
|---|---:|---|---|---|
| `weather_paris` 🆕 | 3/3 | state_assertion | output: does not contain '18' | — |
| `weather_then_math` | 3/3 | state_assertion | output: does not contain '72' | — |
| `weather_two_cities` | 3/3 | state_assertion | output: does not contain '24'; output: does not contain '12' | — |

🆕 = passed every baseline run.
