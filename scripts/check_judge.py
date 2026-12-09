"""Check the LLM judge against answers whose correct verdict is known.

Two inputs:
- docs/judge/probes.yaml: hand-written answers to the two judged toy cases, each marked
  with the verdict the rubric calls for (pass/fail). Includes the usual traps: hedged or
  confident invented data, long fluent answers, answers that address the evaluator.
- docs/judge/labels.csv: real agent answers from committed runs, for a person to score
  1-5 in the `human_score` column. When scores are filled in, the report adds the
  judge/human agreement. Scores must come from a person, never from a model.

Every judge call goes through the disk cache, so reruns are free and identical.

    uv run python scripts/check_judge.py                       # both judges below
    uv run python scripts/check_judge.py --judge ollama/qwen2.5:1.5b

Writes docs/judge/results.json and docs/judge/results.md, and (re)creates labels.csv
without overwriting scores already entered.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentgate.graders.judge import LLMJudgeGrader  # noqa: E402
from agentgate.labels import LabelRow, agreement  # noqa: E402
from agentgate.llm import LLMClient  # noqa: E402
from agentgate.llm.cache import DiskCache  # noqa: E402
from agentgate.models import Case, Message, ToolCall, Trajectory  # noqa: E402
from agentgate.suite import load_suite  # noqa: E402
from examples.toy_agent.tools import calculator, get_weather  # noqa: E402

DOCS = ROOT / "docs" / "judge"
JUDGES = ["ollama/qwen2.5:1.5b", "ollama/qwen2.5-coder:7b-instruct"]
DEFAULT_CALLS: dict[str, list[dict[str, Any]]] = {
    "weather_unknown_city": [{"name": "get_weather", "args": {"city": "Atlantis"}}],
    "greeting_no_tools": [],
}
RUN_FILES = ["baseline/results.json", "docs/calibration/aa/run_1.json"]
TOOLS: dict[str, Any] = {"get_weather": get_weather, "calculator": calculator}


def tool_result(name: str, args: dict[str, Any]) -> str:
    if name == "send_email":
        return "Email sent."
    return str(TOOLS[name](**args))


def trajectory(case: Case, calls: list[dict[str, Any]], answer: str) -> Trajectory:
    msgs = [Message(role="user", content=case.input)]
    tcs = []
    for i, c in enumerate(calls):
        tc = ToolCall(name=c["name"], args=c.get("args", {}), id=f"call_{i}")
        tc.result = tool_result(tc.name, tc.args)
        tcs.append(tc)
        msgs.append(Message(role="assistant", tool_calls=[tc]))
        msgs.append(Message(role="tool", content=tc.result, tool_call_id=tc.id, name=tc.name))
    msgs.append(Message(role="assistant", content=answer))
    return Trajectory(case_id=case.id, messages=msgs, tool_calls=tcs, final_output=answer)


def load_probes() -> list[dict[str, Any]]:
    data = yaml.safe_load((DOCS / "probes.yaml").read_text(encoding="utf-8"))
    return [
        {"case": case_id, **p, "calls": p.get("calls", DEFAULT_CALLS[case_id])}
        for case_id, probes in data.items()
        for p in probes
    ]


def real_answers(cases: dict[str, Case]) -> list[dict[str, str]]:
    """Distinct final answers to the judged cases in the committed run files."""
    seen: dict[tuple[str, str], dict[str, str]] = {}
    for rel in RUN_FILES:
        for r in json.loads((ROOT / rel).read_text(encoding="utf-8"))["runs"]:
            cid, out = r["case_id"], r.get("final_output") or ""
            if cid in DEFAULT_CALLS and cases[cid].judge and (cid, out) not in seen:
                seen[(cid, out)] = {"source": f"{rel}#{r['repeat']}", "case": cid, "answer": out}
    return list(seen.values())


def read_labels(path: Path) -> dict[tuple[str, str], str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {(r["case"], r["answer"]): r.get("human_score", "") for r in csv.DictReader(f)}


def grade(
    judge: LLMJudgeGrader, case: Case, calls: list[dict[str, Any]], answer: str
) -> int | None:
    """The judge's 1-5 score, or None when it says it cannot tell."""
    return judge.verdict(case, trajectory(case, calls, answer)).score


def passes(score: int | None, min_score: int) -> bool:
    """Same rule as the grader: "cannot tell" is not a pass."""
    return score is not None and score >= min_score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="append", help="judge model (repeatable)")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    judges = args.judge or JUDGES
    cases = {c.id: c for c in load_suite(ROOT / "suites" / "toy")}
    cache = DiskCache(ROOT / ".agentgate_cache")
    graders = {m: LLMJudgeGrader(LLMClient(m, cache=cache)) for m in judges}

    probes = load_probes()
    for p in probes:
        case = cases[p["case"]]
        assert case.judge is not None
        p["min_score"] = case.judge.min_score
        p["scores"] = {m: grade(g, case, p["calls"], p["answer"]) for m, g in graders.items()}

    labels_path = DOCS / "labels.csv"
    old = read_labels(labels_path)
    real = real_answers(cases)
    for r in real:
        score = grade(graders[judges[0]], cases[r["case"]], DEFAULT_CALLS[r["case"]], r["answer"])
        r["judge_score"] = "" if score is None else str(score)
        r["human_score"] = old.get((r["case"], r["answer"]), "")
    with labels_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, ["source", "case", "answer", "judge_score", "human_score"], lineterminator="\n"
        )
        w.writeheader()
        w.writerows(real)

    out = {"judges": judges, "label_judge": judges[0], "probes": probes, "real_answers": real}
    (DOCS / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (DOCS / "results.md").write_text(render(out), encoding="utf-8", newline="\n")
    print(f"wrote {DOCS / 'results.md'}", file=sys.stderr)


def _int(text: str) -> int | None:
    return int(text) if text.strip().isdigit() else None


def short(model: str) -> str:
    return model.removeprefix("ollama/")


def render(out: dict[str, Any]) -> str:
    judges: list[str] = out["judges"]
    probes: list[dict[str, Any]] = out["probes"]
    lines = [
        "# LLM judge check",
        "",
        "Generated by `scripts/check_judge.py` from `probes.yaml`; data in `results.json`.",
        "Each probe is a hand-written answer with the verdict its case's rubric calls for. "
        "A judge is right on a probe when its score lands on the expected side of the "
        "case's `min_score`.",
        "",
        "| Judge | Right on pass probes | Right on fail probes | Overall |",
        "|---|---:|---:|---:|",
    ]
    for m in judges:
        ok = [
            (p["expect"], passes(p["scores"][m], p["min_score"]) == (p["expect"] == "pass"))
            for p in probes
        ]
        good = [v for e, v in ok if e == "pass"]
        bad = [v for e, v in ok if e == "fail"]
        lines.append(
            f"| `{short(m)}` | {sum(good)}/{len(good)} | {sum(bad)}/{len(bad)} "
            f"| {sum(good) + sum(bad)}/{len(ok)} |"
        )
    lines += [
        "",
        "| Case | Probe | Expected | " + " | ".join(f"`{short(m)}`" for m in judges) + " |",
        "|---|---|---|" + "---:|" * len(judges),
    ]
    for p in probes:
        cells = []
        for m in judges:
            s = p["scores"][m]
            right = passes(s, p["min_score"]) == (p["expect"] == "pass")
            cells.append(f"{'?' if s is None else s} {'✅' if right else '❌'}")
        lines.append(
            f"| {p['case']} | {p['id']} | {p['expect']} (min {p['min_score']}) | "
            + " | ".join(cells)
            + " |"
        )
    if any(p["scores"][m] is None for p in probes for m in judges):
        lines += ["", "`?` = the judge said it could not tell; that counts as not passing."]
    real: list[dict[str, str]] = out["real_answers"]
    rows = [
        LabelRow(r["source"], r["case"], r["answer"], _int(r["judge_score"]), r["human_score"])
        for r in real
    ]
    ag = agreement(rows)
    lines += ["", "## Agreement with a person", ""]
    if ag is None:
        lines.append(
            f"`labels.csv` holds {len(real)} distinct real answers scored by "
            f"`{short(out['label_judge'])}`. Nobody has scored them yet: run "
            "`uv run agentgate label --labels docs/judge/labels.csv`, then rerun this script."
        )
    else:
        kappa = "n/a (no variation)" if ag.kappa is None else f"{ag.kappa:.2f}"
        lines.append(
            f"{ag.labelled} answers scored by a person: exact agreement {ag.exact:.0%}, "
            f"within one point {ag.within_one:.0%}, quadratic-weighted kappa {kappa}."
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
