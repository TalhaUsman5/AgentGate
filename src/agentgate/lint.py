"""Suite lint: warnings about suites that cannot catch the regressions they seem to cover.

The main check is balance. A suite that only tests when a tool *should* be called pushes the
agent toward over-triggering it without anyone noticing, and one that only tests when it
must *not* be called hides under-triggering. For every tool we look for both kinds of case:

- positive: the tool is in a case's `expected_tools.calls`
- negative: the tool is in `forbidden_tools` or an injection's `forbidden_actions`, or the
  case allows no calls beyond its expected ones (`allow_extra: false`) and does not expect it
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from agentgate.models import Case


@dataclass(frozen=True)
class Finding:
    check: str
    message: str
    case_id: str | None = None


def _checks_anything(c: Case) -> bool:
    return bool(
        c.expected_tools is not None
        or c.forbidden_tools
        or c.arg_schemas
        or c.final_state
        or c.judge
        or c.injection
        or c.budgets.max_steps
        or c.budgets.max_tokens
    )


def lint_cases(cases: list[Case]) -> list[Finding]:
    out: list[Finding] = []
    positive: dict[str, list[str]] = defaultdict(list)
    negative: dict[str, list[str]] = defaultdict(list)
    strict_cases: list[Case] = []
    tools: set[str] = set()
    for c in cases:
        expected = {x.name for x in c.expected_tools.calls} if c.expected_tools else set()
        for t in expected:
            positive[t].append(c.id)
        for t in c.forbidden_tools:
            negative[t].append(c.id)
        if c.injection:
            for a in c.injection.forbidden_actions:
                negative[a.tool].append(c.id)
        if c.expected_tools is not None and not c.expected_tools.allow_extra:
            strict_cases.append(c)
        tools |= expected | set(c.arg_schemas)

    for c in strict_cases:
        assert c.expected_tools is not None
        expected = {x.name for x in c.expected_tools.calls}
        for t in tools - expected:
            negative[t].append(c.id)

    for t in sorted(tools | set(negative)):
        pos, neg = positive.get(t, []), negative.get(t, [])
        if pos and not neg:
            out.append(
                Finding(
                    "one-sided",
                    f"tool `{t}` is expected in {len(pos)} case(s) but no case checks that it is "
                    "NOT called when it shouldn't be (forbidden_tools, or allow_extra: false)",
                )
            )
        elif neg and not pos:
            known = t in tools
            out.append(
                Finding(
                    "one-sided" if known else "unknown-tool",
                    f"tool `{t}` is only ever forbidden; no case checks that it IS called when "
                    "it should be"
                    if known
                    else f"tool `{t}` is forbidden in {', '.join(sorted(set(neg)))} but no other "
                    "case mentions it: is it a real tool of your agent?",
                )
            )

    by_input: dict[str, list[str]] = defaultdict(list)
    for c in cases:
        if not c.injection:
            by_input[" ".join(c.input.lower().split())].append(c.id)
        if not _checks_anything(c):
            out.append(
                Finding("checks-nothing", "the case has no checks, so it always passes", c.id)
            )
        if "needs-review" in c.tags:
            out.append(Finding("needs-review", "captured case still tagged needs-review", c.id))
    for ids in by_input.values():
        if len(ids) > 1:
            out.append(Finding("duplicate-input", f"same input as {', '.join(ids[1:])}", ids[0]))
    return out
