"""AgentGate command line: `agentgate run`, `agentgate compare`, `agentgate report`."""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv

from agentgate.adapters import AgentAdapter, HTTPAdapter
from agentgate.compare.comparator import CAPABILITY
from agentgate.config import Config, load_config
from agentgate.cost import choose_price_model, litellm_price_map, make_pricer
from agentgate.environment import build_environment
from agentgate.graders.base import Grader
from agentgate.graders.deterministic import deterministic_graders
from agentgate.graders.injection import InjectionGrader
from agentgate.graders.judge import LLMJudgeGrader
from agentgate.llm import ChatModel, LLMClient, default_model
from agentgate.llm.cache import DiskCache
from agentgate.models import Case, CaseRun, TranscriptRun
from agentgate.runner import (
    new_meta,
    run_suite,
    transcripts_path,
    write_results,
    write_transcripts,
)
from agentgate.suite import load_injection_suite, load_suite

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


@app.callback()
def _main() -> None:
    load_dotenv(Path.cwd() / ".env")


ConfigOpt = Annotated[
    Path | None, typer.Option("--config", "-c", help="Config file (default: ./agentgate.yaml)")
]


def load_adapter(spec: str, llm: ChatModel) -> AgentAdapter:
    """Import `module:factory` (relative to the current directory) and build the adapter."""
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise typer.BadParameter(f"adapter must look like module:factory, got {spec!r}")
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    factory: Any = getattr(importlib.import_module(module_name), attr)
    adapter: AgentAdapter = factory(llm)
    return adapter


def load_cases(cfg: Config) -> list[Case]:
    cases = load_suite(cfg.suite)
    if cfg.injection_suite:
        cases += load_injection_suite(cfg.injection_suite)
    if cfg.capability_suite:
        cases += [
            c.model_copy(update={"tags": [*c.tags, CAPABILITY]}) if CAPABILITY not in c.tags else c
            for c in load_suite(cfg.capability_suite)
        ]
    return cases


def build_graders(cfg: Config, cache: DiskCache | None, judge: bool = True) -> list[Grader]:
    graders = [*deterministic_graders(), InjectionGrader()]
    if judge:
        graders.append(LLMJudgeGrader(LLMClient(cfg.judge_model or default_model(), cache=cache)))
    return graders


def _print_run(run: CaseRun) -> None:
    status = "PASS" if run.passed else "FAIL"
    failed = ", ".join(g.grader for g in run.grades if not g.passed)
    typer.echo(f"  {status}  {run.case_id} #{run.repeat}" + (f"  ({failed})" if failed else ""))


def _override(cfg: Config, **values: Any) -> Config:
    return cfg.model_copy(update={k: v for k, v in values.items() if v is not None})


@app.command()
def run(
    config: ConfigOpt = None,
    suite: Annotated[str | None, typer.Option(help="Suite file or directory")] = None,
    injection_suite: Annotated[str | None, typer.Option(help="Injection payloads dir")] = None,
    adapter: Annotated[str | None, typer.Option(help="module:factory building the agent")] = None,
    http_url: Annotated[str | None, typer.Option(help="Use HTTPAdapter on this URL")] = None,
    model: Annotated[str | None, typer.Option(help="e.g. ollama/qwen2.5:1.5b")] = None,
    judge_model: Annotated[str | None, typer.Option(help="Model for the LLM judge")] = None,
    repeats: Annotated[int | None, typer.Option("--repeats", "-n", min=1)] = None,
    out: Annotated[Path, typer.Option(help="Where to write results.json")] = Path("results.json"),
    no_cache: Annotated[bool, typer.Option(help="Bypass the disk cache")] = False,
    no_judge: Annotated[bool, typer.Option(help="Skip the LLM-judge grader")] = False,
    trace: Annotated[bool, typer.Option(help="Send traces to Phoenix (tracing extra)")] = False,
    transcripts: Annotated[
        bool,
        typer.Option(help="Also write <out>.transcripts.json (every conversation, for review)"),
    ] = True,
) -> None:
    """Run the suite N times per case and write results.json."""
    cfg = _override(
        load_config(config),
        suite=suite,
        injection_suite=injection_suite,
        adapter=adapter,
        http_url=http_url,
        model=model,
        judge_model=judge_model,
        repeats=repeats,
    )
    model_name = cfg.model or default_model()
    if cfg.judge_model is None:
        cfg = cfg.model_copy(
            update={"judge_model": os.environ.get("AGENTGATE_JUDGE_MODEL") or model_name}
        )
    cache = None if no_cache else DiskCache(cfg.cache_dir)
    cases = load_cases(cfg)
    unreviewed = [c.id for c in cases if "needs-review" in c.tags]
    if unreviewed:
        typer.echo(
            f"warning: {len(unreviewed)} captured case(s) still tagged needs-review: "
            + ", ".join(unreviewed),
            err=True,
        )
    if cfg.http_url:
        agent: AgentAdapter = HTTPAdapter(cfg.http_url)
    elif cfg.adapter:
        agent = load_adapter(cfg.adapter, LLMClient(model_name, cache=cache))
    else:
        raise typer.BadParameter("set --adapter or --http-url (or put one in agentgate.yaml)")
    price_map = litellm_price_map()
    price_model = cfg.price_model or choose_price_model(model_name, price_map)
    tracer = None
    if trace:
        from agentgate.tracing import PhoenixTracer

        tracer = PhoenixTracer.setup(cfg.phoenix_url)
        typer.echo(f"Tracing to {tracer.base_url}")
    typer.echo(f"Running {len(cases)} cases x {cfg.repeats} on {model_name}")
    collected: list[TranscriptRun] | None = [] if transcripts else None
    results = run_suite(
        cases,
        agent,
        build_graders(cfg, cache, judge=not no_judge),
        meta=new_meta(cfg.suite, model_name, cfg.repeats, cfg.judge_model, price_model),
        pricer=make_pricer(price_model, price_map),
        tracer=tracer,
        progress=_print_run,
        env=build_environment(cfg.environment),
        transcripts=collected,
    )
    if tracer is not None:
        tracer.shutdown()
    write_results(results, out)
    if collected is not None:
        write_transcripts(results.meta, collected, transcripts_path(out))
        typer.echo(f"transcripts -> {transcripts_path(out)}")
    m = results.metrics
    typer.echo(f"pass_rate={m.get('pass_rate', 0):.1%}  runs={len(results.runs)}  -> {out}")
    if cache is not None:
        typer.echo(f"cache: {cache.hits} hits, {cache.misses} misses")


@app.command()
def lint(
    config: ConfigOpt = None,
    strict: Annotated[bool, typer.Option(help="Exit 1 if there are warnings")] = False,
) -> None:
    """Warn about suites that can't catch what they seem to test (e.g. one-sided tools)."""
    from agentgate.lint import lint_cases

    cfg = load_config(config)
    cases = load_cases(cfg)
    findings = lint_cases(cases)
    for f in findings:
        where = f" [{f.case_id}]" if f.case_id else ""
        typer.echo(f"warning ({f.check}){where}: {f.message}")
    typer.echo(f"{len(cases)} cases, {len(findings)} warning(s)")
    if findings and strict:
        raise typer.Exit(1)


@app.command()
def init(
    http_url: Annotated[
        str | None, typer.Option(help="Your agent's HTTP endpoint (omit for a LangGraph adapter)")
    ] = None,
    start_command: Annotated[
        str, typer.Option(help="Starts the HTTP agent in CI (HTTP mode)")
    ] = "npm ci && npm start",
    adapter: Annotated[
        str, typer.Option(help="module:factory building your agent (LangGraph mode)")
    ] = "my_agent.agentgate:build_adapter",
    model: Annotated[str, typer.Option(help="Ollama model, without the ollama/ prefix")] = (
        "qwen2.5:1.5b"
    ),
    repeats: Annotated[int, typer.Option(min=1, help="Runs per case")] = 3,
    suite: Annotated[str, typer.Option(help="Directory for your test cases")] = "suites/agent",
    injection_suite: Annotated[
        str, typer.Option(help="Directory for injection payloads ('' to skip)")
    ] = "",
    comment: Annotated[bool, typer.Option(help="Post a PR comment")] = True,
    fail_on_regression: Annotated[bool, typer.Option(help="Fail the check on regression")] = True,
    directory: Annotated[Path, typer.Option(help="Project root")] = Path("."),
    force: Annotated[bool, typer.Option(help="Overwrite existing files")] = False,
) -> None:
    """Write agentgate.yaml, a CI workflow and starter suites into your project."""
    from agentgate.scaffold import GIT, InitOptions, baseline_commands, init_files

    if http_url is not None and not re.match(r"^https?://\S+$", http_url):
        raise typer.BadParameter("use a full http:// or https:// URL", param_hint="--http-url")
    if http_url is None and not re.match(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$", adapter):
        raise typer.BadParameter("use module.path:function", param_hint="--adapter")
    opts = InitOptions(
        mode="http" if http_url else "lg",
        adapter=adapter,
        url=http_url or "",
        start=start_command,
        model=model,
        repeats=repeats,
        suite=suite,
        inj=injection_suite,
        comment=comment,
        fail=fail_on_regression,
    )
    skipped = []
    for rel, content in init_files(opts).items():
        path = directory / rel
        if path.exists() and not force:
            skipped.append(rel)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        typer.echo(f"wrote {rel}")
    for rel in skipped:
        typer.echo(f"skipped {rel} (exists; --force overwrites)")
    typer.echo("\nNext steps:")
    if opts.mode == "lg":
        typer.echo(f'  uv add "agentgate @ {GIT}"')
        typer.echo(f"  write {adapter.split(':')[0].replace('.', '/')}.py with build_adapter(llm)")
    typer.echo(f"  edit {opts.suite}/starter.yaml for your agent, then record a baseline:")
    for line in baseline_commands(opts).splitlines():
        typer.echo(f"  {line}")


@app.command()
def capture(
    conversation: Annotated[Path, typer.Argument(help="JSON conversation (list of messages)")],
    case_id: Annotated[str, typer.Option("--id", help="Id for the new case")],
    out: Annotated[
        Path | None, typer.Option(help="Output file (default: suites/captured/<id>.yaml)")
    ] = None,
    note: Annotated[str, typer.Option(help="What went wrong, kept as the description")] = "",
    forbid: Annotated[
        list[str] | None, typer.Option(help="Tool the agent must not call (repeatable)")
    ] = None,
    must_contain: Annotated[
        list[str] | None, typer.Option(help="Text the answer must contain (repeatable)")
    ] = None,
    must_not_contain: Annotated[
        list[str] | None, typer.Option(help="Text the answer must not contain (repeatable)")
    ] = None,
    keep_pii: Annotated[bool, typer.Option(help="Do not redact personal data")] = False,
    force: Annotated[bool, typer.Option(help="Overwrite an existing file")] = False,
) -> None:
    """Turn a recorded conversation into a draft test case to review and commit."""
    from agentgate.capture import CaptureError, draft_case

    if not re.match(r"^[A-Za-z0-9_.-]+$", case_id):
        raise typer.BadParameter("letters, digits, '_', '.' and '-' only", param_hint="--id")
    try:
        data = json.loads(conversation.read_text(encoding="utf-8"))
        draft = draft_case(
            data,
            case_id,
            source=conversation.name,
            note=note,
            forbid=forbid,
            must_contain=must_contain,
            must_not_contain=must_not_contain,
            redact=not keep_pii,
        )
    except (OSError, json.JSONDecodeError, CaptureError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    path = out or Path("suites/captured") / f"{case_id}.yaml"
    if path.exists() and not force:
        typer.echo(f"error: {path} exists (--force overwrites)", err=True)
        raise typer.Exit(2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(draft.yaml_text, encoding="utf-8", newline="\n")
    typer.echo(f"wrote {path} (tagged needs-review: edit the expected behaviour, then untag)")
    if draft.redacted:
        kinds = ", ".join(f"{n} {k.lower()}" for k, n in sorted(draft.redacted.items()))
        typer.echo(f"redacted {kinds}; check the file before committing it")
    elif keep_pii:
        typer.echo("not redacted (--keep-pii): check the file for personal data")


ResultsOpt = Annotated[Path, typer.Option(help="results.json of the run under test")]
BaselineOpt = Annotated[Path, typer.Option(help="results.json to compare against")]


def _comparison(results: Path, baseline: Path, config: Path | None) -> tuple[Any, Any]:
    from agentgate.compare import compare as do_compare
    from agentgate.runner import read_results

    current = read_results(results)
    return current, do_compare(current, read_results(baseline), load_config(config))


@app.command()
def compare(
    results: ResultsOpt = Path("results.json"),
    baseline: BaselineOpt = Path("baseline/results.json"),
    config: ConfigOpt = None,
    out: Annotated[Path | None, typer.Option(help="Write comparison JSON here")] = None,
) -> None:
    """Compare against a baseline with bootstrap CIs. Exits 1 on regression."""
    from agentgate.report.markdown import fmt_delta, fmt_value

    _, cmp = _comparison(results, baseline, config)
    for m in cmp.metrics:
        flag = "REGRESSED" if m.regressed else "improved" if m.improved else ""
        typer.echo(
            f"  {m.name:<28} {fmt_value(m.fmt, m.baseline):>12} -> "
            f"{fmt_value(m.fmt, m.current):>12}  ({fmt_delta(m.fmt, m.delta)}, CI "
            f"[{fmt_delta(m.fmt, m.ci_low)}, {fmt_delta(m.fmt, m.ci_high)}])  {flag}"
        )
    for mm in cmp.missing_metrics:
        typer.echo(
            f"  {mm.name:<28} {fmt_value(mm.fmt, mm.baseline):>12} -> "
            f"{'(none)':>12}  no samples in this run  NOT MEASURED"
        )
    if out:
        data = cmp.model_dump(mode="json")
        data["regressed"] = cmp.regressed
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if cmp.regressed:
        names = [m.name for m in cmp.regressions] + [m.name for m in cmp.missing_metrics]
        typer.echo("REGRESSION: " + ", ".join(names))
        raise typer.Exit(1)
    typer.echo("No regressions.")


@app.command()
def report(
    results: ResultsOpt = Path("results.json"),
    baseline: Annotated[Path | None, typer.Option(help="Baseline results.json")] = None,
    config: ConfigOpt = None,
    out: Annotated[Path, typer.Option(help="Markdown output")] = Path("comment.md"),
    badge: Annotated[Path | None, typer.Option(help="shields.io badge JSON output")] = None,
    run_url: Annotated[str | None, typer.Option(help="Link to the CI run")] = None,
) -> None:
    """Write the Markdown PR comment (and optionally badge JSON)."""
    from agentgate.labels import load_agreement
    from agentgate.report import badge as make_badge
    from agentgate.report import render_comparison, render_results
    from agentgate.runner import read_results

    labels = load_config(config).judge_labels
    regressed = False
    if baseline is not None and baseline.exists():
        current, cmp = _comparison(results, baseline, config)
        regressed = cmp.regressed
        text = render_comparison(cmp, current, run_url, load_agreement(labels, current))
    else:
        current = read_results(results)
        text = render_results(current, run_url, load_agreement(labels, current))
    out.write_text(text, encoding="utf-8")
    typer.echo(f"wrote {out}")
    if badge:
        badge.write_text(json.dumps(make_badge(current, regressed)) + "\n", encoding="utf-8")
        typer.echo(f"wrote {badge}")


@app.command()
def label(
    results: ResultsOpt = Path("results.json"),
    labels: Annotated[
        Path | None, typer.Option(help="Labels CSV (default: judge_labels from config)")
    ] = None,
    config: ConfigOpt = None,
) -> None:
    """Score judged answers yourself, without seeing the judge's score, to measure the judge.

    Adds the distinct answers the judge scored in RESULTS to the labels CSV, then asks for a
    score for each unlabelled one. Progress is saved after every answer: quit any time."""
    from agentgate.labels import agreement, collect, read_labels, write_labels
    from agentgate.runner import read_results

    cfg = load_config(config)
    path = labels or Path(cfg.judge_labels or "judge_labels.csv")
    rows = read_labels(path) if path.exists() else []
    current = read_results(results) if results.exists() else None
    if current is not None:
        new = collect(current, f"{results.as_posix()}@{current.meta.git_sha or '?'}", rows)
        rows += new
        write_labels(path, rows)
        typer.echo(f"{len(new)} new judged answer(s) from {results} -> {path}")
    if not rows:
        raise typer.BadParameter(f"nothing to label: no judged answers in {results} or {path}")
    try:
        cases = {c.id: c for c in load_cases(cfg)}
    except Exception:  # labelling still works without the suite, just with less context
        cases = {}
    todo = [r for r in rows if not r.human_score]
    typer.echo(f"{len(todo)} to label. Keys: 1-5 score, u = can't tell, s = skip, q = quit.")
    for i, row in enumerate(todo, 1):
        case = cases.get(row.case)
        typer.echo(f"\n--- [{i}/{len(todo)}] {row.case}")
        if case is not None:
            typer.echo(f"Request: {case.input}")
            if case.judge is not None:
                typer.echo(f"Rubric:  {case.judge.rubric.strip()}")
        typer.echo(f"Answer:  {row.answer}")
        key = ""
        while key not in {"1", "2", "3", "4", "5", "u", "s", "q"}:
            key = typer.prompt("Score", default="s").strip().lower()
        if key == "q":
            break
        if key != "s":
            row.human_score = key
            write_labels(path, rows)
    ag = agreement(rows, current)
    if ag is None:
        typer.echo("No labelled answers with a judge score yet.")
    else:
        kappa = "n/a" if ag.kappa is None else f"{ag.kappa:.2f}"
        typer.echo(
            f"Judge vs you on {ag.labelled} answers: exact {ag.exact:.0%}, "
            f"within one point {ag.within_one:.0%}, weighted kappa {kappa}"
        )
    if not cfg.judge_labels:
        typer.echo(
            f"Add `judge_labels: {path.as_posix()}` to agentgate.yaml to show this in reports."
        )


@app.command()
def serve(
    results: ResultsOpt = Path("results.json"),
    host: str = "127.0.0.1",
    port: int = 9108,
) -> None:
    """Serve Prometheus /metrics for a results.json (needs the `metrics` extra)."""
    try:
        import uvicorn

        from agentgate.report.prometheus import create_app
    except ImportError as exc:  # pragma: no cover
        raise typer.BadParameter("install the metrics extra: agentgate[metrics]") from exc
    uvicorn.run(create_app(results), host=host, port=port)
