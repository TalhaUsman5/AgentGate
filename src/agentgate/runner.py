"""Run every case N times through an adapter, grade each run, and collect results."""

from __future__ import annotations

import contextlib
import json
import subprocess
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from agentgate import __version__
from agentgate.adapters import AgentAdapter
from agentgate.cost import Pricer
from agentgate.environment import ENV_GRADER, ENV_KEY, TrialEnvironment
from agentgate.graders.base import Grader
from agentgate.metrics import summarize
from agentgate.models import (
    Case,
    CaseRun,
    GradeResult,
    RunMeta,
    RunResults,
    Trajectory,
    TranscriptRun,
    Transcripts,
)

Progress = Callable[[CaseRun], None]


class CaseTracer(Protocol):
    """Opens a trace around one case run and yields its trace id (or None)."""

    def case_span(
        self, case: Case, repeat: int
    ) -> contextlib.AbstractContextManager[str | None]: ...

    def trace_url(self, trace_id: str) -> str | None: ...


class NoTracer:
    @contextlib.contextmanager
    def case_span(self, case: Case, repeat: int) -> Iterator[str | None]:
        yield None

    def trace_url(self, trace_id: str) -> str | None:
        return None


def grade_trajectory(case: Case, traj: Trajectory, graders: list[Grader]) -> list[GradeResult]:
    grades = []
    for grader in graders:
        try:
            g = grader.grade(case, traj)
        except Exception as exc:  # a broken grader must not hide other results
            g = GradeResult(
                grader=grader.name,
                passed=False,
                reason=f"grader error: {type(exc).__name__}: {exc}",
            )
        if g is not None:
            grades.append(g)
    return grades


def redundant_calls(traj: Trajectory) -> int:
    """Count tool calls that repeat an earlier call with the same name and arguments."""
    seen: set[str] = set()
    repeats = 0
    for tc in traj.tool_calls:
        key = tc.name + json.dumps(tc.args, sort_keys=True, default=str)
        repeats += key in seen
        seen.add(key)
    return repeats


def to_case_run(
    case: Case,
    repeat: int,
    traj: Trajectory,
    grades: list[GradeResult],
    pricer: Pricer,
    trace_url: str | None = None,
) -> CaseRun:
    return CaseRun(
        case_id=case.id,
        repeat=repeat,
        passed=all(g.passed for g in grades),
        grades=grades,
        tokens_in=traj.tokens_in,
        tokens_out=traj.tokens_out,
        latency_s=round(traj.latency_s, 4),
        steps=traj.steps,
        cost_usd=pricer(traj.tokens_in, traj.tokens_out),
        trace_id=traj.trace_id,
        trace_url=trace_url,
        error=traj.error,
        final_output=traj.final_output,
        tags=case.tags,
        redundant_calls=redundant_calls(traj),
    )


def run_case(
    case: Case,
    repeat: int,
    adapter: AgentAdapter,
    graders: list[Grader],
    pricer: Pricer,
    tracer: CaseTracer,
    env: TrialEnvironment | None = None,
) -> CaseRun:
    return run_case_with_trajectory(case, repeat, adapter, graders, pricer, tracer, env)[0]


def transcript_run(case: Case, run: CaseRun, traj: Trajectory) -> TranscriptRun:
    return TranscriptRun(
        case_id=case.id,
        repeat=run.repeat,
        input=case.input,
        passed=run.passed,
        grades=run.grades,
        messages=traj.messages,
        final_output=traj.final_output,
        final_state=traj.final_state,
        error=traj.error,
        trace_url=run.trace_url,
        tags=case.tags,
    )


def run_case_with_trajectory(
    case: Case,
    repeat: int,
    adapter: AgentAdapter,
    graders: list[Grader],
    pricer: Pricer,
    tracer: CaseTracer,
    env: TrialEnvironment | None = None,
) -> tuple[CaseRun, Trajectory]:
    with tracer.case_span(case, repeat) as trace_id:
        setup_error = _prepare(case, repeat, adapter, env)
        if setup_error:
            # Running the agent on a dirty or broken environment would grade the fixture,
            # not the agent: record the failure and skip the trial.
            traj = Trajectory(case_id=case.id, error=setup_error)
            grades = [GradeResult(grader=ENV_GRADER, passed=False, reason=setup_error)]
        else:
            traj = adapter.run(case, repeat=repeat)
            state_error = _read_state(case, repeat, traj, env)
            grades = grade_trajectory(case, traj, graders)
            if state_error:
                grades.append(GradeResult(grader=ENV_GRADER, passed=False, reason=state_error))
        if trace_id:
            traj.trace_id = trace_id
    url = tracer.trace_url(traj.trace_id) if traj.trace_id else None
    return to_case_run(case, repeat, traj, grades, pricer, url), traj


def _prepare(
    case: Case, repeat: int, adapter: AgentAdapter, env: TrialEnvironment | None
) -> str | None:
    """Reset the adapter (if it has a `reset` hook) and the environment before a trial."""
    try:
        reset = getattr(adapter, "reset", None)
        if callable(reset):
            reset(case, repeat)
        if env is not None:
            env.before(case, repeat)
    except Exception as exc:
        return f"environment setup failed: {exc}"
    return None


def _read_state(
    case: Case, repeat: int, traj: Trajectory, env: TrialEnvironment | None
) -> str | None:
    """Put the environment's real state in `final_state["env"]` for state assertions."""
    if env is None:
        return None
    try:
        state = env.after(case, repeat)
    except Exception as exc:
        return f"environment state failed: {exc}"
    if state is not None:
        traj.final_state[ENV_KEY] = state
    return None


def run_suite(
    cases: list[Case],
    adapter: AgentAdapter,
    graders: list[Grader],
    *,
    meta: RunMeta,
    pricer: Pricer,
    tracer: CaseTracer | None = None,
    progress: Progress | None = None,
    env: TrialEnvironment | None = None,
    transcripts: list[TranscriptRun] | None = None,
) -> RunResults:
    """Run every case `meta.repeats` times. Pass a list as `transcripts` to also collect the
    full conversation of every run (see `write_transcripts`)."""
    tracer = tracer or NoTracer()
    start = time.perf_counter()
    runs: list[CaseRun] = []
    for case in cases:
        for repeat in range(meta.repeats):
            run, traj = run_case_with_trajectory(
                case, repeat, adapter, graders, pricer, tracer, env
            )
            runs.append(run)
            if transcripts is not None:
                transcripts.append(transcript_run(case, run, traj))
            if progress:
                progress(run)
    meta = meta.model_copy(update={"duration_s": round(time.perf_counter() - start, 2)})
    return RunResults(meta=meta, runs=runs, metrics=summarize(runs))


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def new_meta(
    suite: str, model: str, repeats: int, judge_model: str | None, price_model: str | None
) -> RunMeta:
    return RunMeta(
        agentgate_version=__version__,
        suite=suite,
        model=model,
        judge_model=judge_model,
        price_model=price_model,
        repeats=repeats,
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        git_sha=git_sha(),
    )


def write_results(results: RunResults, path: str | Path) -> None:
    Path(path).write_text(results.model_dump_json(indent=2) + "\n", encoding="utf-8")


def transcripts_path(results_path: str | Path) -> Path:
    """`results.json` -> `results.transcripts.json`, next to it."""
    p = Path(results_path)
    return p.with_name(p.stem + ".transcripts.json")


def write_transcripts(meta: RunMeta, runs: list[TranscriptRun], path: str | Path) -> None:
    data = Transcripts(meta=meta, runs=runs)
    Path(path).write_text(data.model_dump_json(indent=1) + "\n", encoding="utf-8")


def read_results(path: str | Path) -> RunResults:
    return RunResults.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
