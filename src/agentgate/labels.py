"""Human labels for judged answers, and how well the LLM judge agrees with them.

An LLM judge is itself a model that can be wrong, so its scores are only as good as its
agreement with people. `agentgate label` collects the distinct judged answers from a run into
a CSV and asks a person to score each one without showing the judge's score; reports then
state the agreement, so a reader can tell how much to trust the judge.

CSV columns: source, case, answer, judge_score, human_score. `human_score` is 1-5, `u`
(the person could not tell either) or empty (not labelled yet).
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from agentgate.models import RunResults

FIELDS = ["source", "case", "answer", "judge_score", "human_score"]
JUDGE = "llm_judge"
UNSURE = "u"
SCORES = range(1, 6)


@dataclass
class LabelRow:
    source: str
    case: str
    answer: str
    judge_score: int | None
    human_score: str = ""

    @property
    def human(self) -> int | None:
        return int(self.human_score) if self.human_score.isdigit() else None


class Agreement(BaseModel):
    labelled: int
    """Answers with both a judge score and a human score."""
    exact: float
    within_one: float
    kappa: float | None
    """Quadratic-weighted Cohen's kappa; None when it is undefined (no variation)."""


def _int(text: str) -> int | None:
    text = text.strip()
    return int(text) if text.isdigit() else None


def read_labels(path: str | Path) -> list[LabelRow]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return [
            LabelRow(
                source=r.get("source", ""),
                case=r["case"],
                answer=r["answer"],
                judge_score=_int(r.get("judge_score") or ""),
                human_score=(r.get("human_score") or "").strip().lower(),
            )
            for r in csv.DictReader(f)
        ]


def write_labels(path: str | Path, rows: Iterable[LabelRow]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for r in rows:
            js = "" if r.judge_score is None else str(r.judge_score)
            w.writerow([r.source, r.case, r.answer, js, r.human_score])


def judged_answers(results: RunResults) -> dict[tuple[str, str], int]:
    """(case, answer) -> judge score, for every run the judge scored."""
    out: dict[tuple[str, str], int] = {}
    for run in results.runs:
        g = next((g for g in run.grades if g.grader == JUDGE), None)
        if g is not None and g.score is not None and run.final_output:
            out.setdefault((run.case_id, run.final_output), int(g.score))
    return out


def collect(results: RunResults, source: str, existing: list[LabelRow]) -> list[LabelRow]:
    """New rows for judged answers not already in `existing` (one per distinct answer)."""
    seen = {(r.case, r.answer) for r in existing}
    rows = []
    for (case, answer), score in judged_answers(results).items():
        if (case, answer) not in seen:
            rows.append(LabelRow(source, case, answer, score))
            seen.add((case, answer))
    return rows


def weighted_kappa(pairs: list[tuple[int, int]]) -> float | None:
    """Quadratic-weighted Cohen's kappa for 1-5 scores: 1 = perfect agreement, 0 = chance."""
    n = len(pairs)
    if n == 0:
        return None
    k = len(SCORES)
    w = [[((i - j) / (k - 1)) ** 2 for j in range(k)] for i in range(k)]
    a_marg = [sum(1 for a, _ in pairs if a == s) / n for s in SCORES]
    b_marg = [sum(1 for _, b in pairs if b == s) / n for s in SCORES]
    observed = sum(w[a - 1][b - 1] for a, b in pairs) / n
    expected = sum(w[i][j] * a_marg[i] * b_marg[j] for i in range(k) for j in range(k))
    if expected == 0:
        return None
    return 1 - observed / expected


def agreement(rows: list[LabelRow], current: RunResults | None = None) -> Agreement | None:
    """Judge vs human on labelled rows. The judge score comes from `current` when it judged
    the same answer (so a changed judge is measured as it is now), else from the CSV."""
    now = judged_answers(current) if current is not None else {}
    pairs = []
    for r in rows:
        judge = now.get((r.case, r.answer), r.judge_score)
        if r.human is not None and judge is not None:
            pairs.append((judge, r.human))
    if not pairs:
        return None
    n = len(pairs)
    return Agreement(
        labelled=n,
        exact=sum(a == b for a, b in pairs) / n,
        within_one=sum(abs(a - b) <= 1 for a, b in pairs) / n,
        kappa=weighted_kappa(pairs),
    )


def load_agreement(path: str | Path | None, current: RunResults | None) -> Agreement | None:
    if not path or not Path(path).exists():
        return None
    return agreement(read_labels(path), current)
