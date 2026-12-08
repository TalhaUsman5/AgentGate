"""Turn a recorded conversation into a draft test case (`agentgate capture`).

Input: a JSON conversation, either a list of chat messages or an object with a
`messages` list. Both OpenAI-style tool calls (`function.name` + JSON `arguments`, results in
`tool` messages) and AgentGate's own trajectory format (`name` + `args`) are understood.

A conversation that went wrong shows what the agent did, not what it should have done, so
the output is a draft: what happened is written as comments, the expected calls are seeded
from the recording for a person to correct, and the case is tagged `needs-review` (and
`agentgate run` warns while that tag is present).

Personal data is redacted by default (emails, phone numbers, card-like numbers, IP
addresses, API keys). Each distinct value maps to one placeholder such as `<EMAIL_1>`
everywhere it appears, so the input and the expected tool arguments stay consistent.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import yaml

from agentgate.models import Case

# Order matters: keys before emails, card numbers before phone numbers.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "KEY",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}"
            r"|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|xox[abprs]-[A-Za-z0-9-]{10,})"
        ),
    ),
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    ("PHONE", re.compile(r"\+?\d[\d ().-]{7,}\d")),
]
_MIN_DIGITS = {"CARD": 13, "PHONE": 9}  # so dates and short numbers survive


class CaptureError(ValueError):
    pass


@dataclass
class Step:
    name: str
    args: dict[str, Any]
    result: str | None = None


@dataclass
class Conversation:
    user_turns: list[str]
    steps: list[Step]
    final_answer: str | None


@dataclass
class Redactor:
    enabled: bool = True
    found: dict[str, str] = field(default_factory=dict)  # original -> placeholder
    counts: dict[str, int] = field(default_factory=dict)

    def _placeholder(self, kind: str, value: str) -> str:
        if value not in self.found:
            self.counts[kind] = self.counts.get(kind, 0) + 1
            self.found[value] = f"<{kind}_{self.counts[kind]}>"
        return self.found[value]

    def text(self, s: str) -> str:
        if not self.enabled:
            return s
        for kind, pattern in _PATTERNS:
            s = pattern.sub(self._sub(kind), s)
        return s

    def _sub(self, kind: str) -> Callable[[re.Match[str]], str]:
        def repl(m: re.Match[str]) -> str:
            value = m.group(0)
            if value.startswith("<") or sum(c.isdigit() for c in value) < _MIN_DIGITS.get(kind, 0):
                return value
            return self._placeholder(kind, value)

        return repl

    def value(self, v: Any) -> Any:
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, dict):
            return {k: self.value(x) for k, x in v.items()}
        if isinstance(v, list):
            return [self.value(x) for x in v]
        return v


def _text(content: Any) -> str:
    """Message content as text: a string, or a list of OpenAI-style content parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        ).strip()
    return str(content)


def _call(tc: dict[str, Any]) -> tuple[str | None, str, dict[str, Any], Any]:
    """(id, name, args, result) from an OpenAI or AgentGate tool call."""
    if "function" in tc:
        fn = tc["function"]
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except json.JSONDecodeError:
            args = {"_raw": raw}
        return tc.get("id"), fn["name"], args if isinstance(args, dict) else {"_raw": args}, None
    return tc.get("id"), tc["name"], dict(tc.get("args") or {}), tc.get("result")


def parse_conversation(data: Any) -> Conversation:
    messages = data.get("messages") if isinstance(data, dict) else data
    if not isinstance(messages, list) or not messages:
        raise CaptureError("expected a list of messages, or an object with a 'messages' list")
    users: list[str] = []
    steps: list[Step] = []
    by_id: dict[str, Step] = {}
    pending: list[Step] = []  # calls without an id, matched to tool messages in order
    final: str | None = None
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or "role" not in m:
            raise CaptureError(f"message {i} has no role")
        role, text = m["role"], _text(m.get("content"))
        if role == "user" and text:
            users.append(text)
        elif role == "assistant":
            for tc in m.get("tool_calls") or []:
                cid, name, args, result = _call(tc)
                step = Step(name, args, None if result is None else str(result))
                steps.append(step)
                if cid:
                    by_id[cid] = step
                elif step.result is None:
                    pending.append(step)
            if text:
                final = text
        elif role == "tool":
            tid = m.get("tool_call_id")
            hit = by_id.get(tid) if tid else (pending.pop(0) if pending else None)
            if hit is not None and hit.result is None:
                hit.result = text
    if not users:
        raise CaptureError("the conversation has no user message")
    return Conversation(users, steps, final)


def _short(value: Any, limit: int = 160) -> str:
    s = " ".join(str(value).split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


@dataclass
class Draft:
    case: Case
    yaml_text: str
    redacted: dict[str, int]


def draft_case(
    data: Any,
    case_id: str,
    *,
    source: str = "conversation",
    note: str = "",
    forbid: list[str] | None = None,
    must_contain: list[str] | None = None,
    must_not_contain: list[str] | None = None,
    redact: bool = True,
) -> Draft:
    conv = parse_conversation(data)
    r = Redactor(enabled=redact)
    users = [r.text(u) for u in conv.user_turns]
    steps = [
        Step(s.name, r.value(s.args), None if s.result is None else r.text(s.result))
        for s in conv.steps
    ]
    final = None if conv.final_answer is None else r.text(conv.final_answer)

    body: dict[str, Any] = {"id": case_id}
    body["description"] = note or f"Captured from {source}; review before relying on it."
    body["input"] = users[0]
    body["tags"] = ["captured", "needs-review"]
    body["expected_tools"] = {
        "mode": "ordered",
        "calls": [{"name": s.name, "args": s.args} for s in steps if s.name not in (forbid or [])],
    }
    if forbid:
        body["forbidden_tools"] = list(forbid)
    checks = [{"path": "output", "op": "contains", "value": v} for v in must_contain or []]
    checks += [{"path": "output", "op": "not_contains", "value": v} for v in must_not_contain or []]
    if checks:
        body["final_state"] = checks
    case = Case.model_validate(body)

    lines = [
        f"# Captured by `agentgate capture` from {source}.",
        "# This is a draft. A conversation that went wrong shows what the agent did, not what",
        "# it should have done. Before committing:",
        "#   1. Fix expected_tools: it is seeded with the calls the agent actually made",
        "#      (minus any --forbid tools).",
        "#   2. Add what must (not) happen: forbidden_tools, final_state checks or a judge rubric.",
        "#   3. Remove the `needs-review` tag (`agentgate run` warns while it is there).",
        "#",
        "# What the agent did:",
    ]
    if not steps:
        lines.append("#   (no tool calls)")
    for n, s in enumerate(steps, 1):
        args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in s.args.items())
        result = "" if s.result is None else f" -> {_short(s.result, 100)}"
        lines.append(f"#   {n}. {s.name}({_short(args, 100)}){result}")
    lines.append(f"# Final answer: {_short(final) if final else '(none)'}")
    if len(users) > 1:
        lines.append("# Later user turns (cases are single-turn, so these are not replayed):")
        lines += [f"#   - {_short(u)}" for u in users[1:]]
    if r.counts:
        kinds = ", ".join(f"{n} {k.lower()}" for k, n in sorted(r.counts.items()))
        lines.append(f"# Redacted: {kinds} (consistent placeholders such as <EMAIL_1>).")
    dumped = yaml.safe_dump(
        {"cases": [body]}, sort_keys=False, allow_unicode=True, width=100, default_flow_style=None
    )
    return Draft(case, "\n".join(lines) + "\n" + dumped, dict(r.counts))
