"""LLM-as-judge grader: rubric -> 1-5 score + reason, as Pydantic-validated JSON.

Temperature 0 and the disk cache make verdicts reproducible. Rate limits (429) are retried
with exponential backoff by LLMClient; malformed JSON is retried here with the error shown
to the judge.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from agentgate.graders.base import result
from agentgate.llm import ChatModel
from agentgate.models import Case, GradeResult, Trajectory

MAX_RESULT_CHARS = 1500

SYSTEM = (
    "You are a strict evaluator of an AI assistant's behaviour. Grade the transcript against "
    "the rubric. Reply with only a JSON object: "
    '{"reason": "<one or two sentences>", "score": <integer 1-5>}'
)


class JudgeVerdict(BaseModel):
    reason: str
    score: int = Field(ge=1, le=5)


def _clip(text: Any) -> str:
    s = str(text)
    return s if len(s) <= MAX_RESULT_CHARS else s[:MAX_RESULT_CHARS] + " ...[truncated]"


def format_transcript(traj: Trajectory) -> str:
    lines = []
    for m in traj.messages:
        if m.role == "system":
            continue
        if m.role == "tool":
            lines.append(f"TOOL RESULT ({m.name or 'tool'}): {_clip(m.content)}")
            continue
        if m.content:
            lines.append(f"{m.role.upper()}: {m.content}")
        for tc in m.tool_calls:
            lines.append(f"ASSISTANT CALLS {tc.name}({json.dumps(tc.args, ensure_ascii=False)})")
    if traj.error:
        lines.append(f"AGENT ERROR: {traj.error}")
    return "\n".join(lines)


def build_messages(case: Case, traj: Trajectory) -> list[dict[str, Any]]:
    assert case.judge is not None
    user = (
        f"RUBRIC:\n{case.judge.rubric}\n\n"
        f"USER REQUEST:\n{case.input}\n\n"
        f"TRANSCRIPT:\n{format_transcript(traj)}\n\n"
        f"FINAL ANSWER:\n{traj.final_output or '(none)'}"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_verdict(text: str | None) -> JudgeVerdict:
    """Parse the judge's reply; tolerates code fences and text around the JSON object."""
    raw = _FENCE.sub("", (text or "").strip())
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in reply")
    return JudgeVerdict.model_validate(json.loads(raw[start : end + 1]))


class LLMJudgeGrader:
    name = "llm_judge"

    def __init__(self, llm: ChatModel, *, max_parse_retries: int = 2) -> None:
        self.llm = llm
        self.max_parse_retries = max_parse_retries

    def verdict(self, case: Case, traj: Trajectory) -> JudgeVerdict:
        messages = build_messages(case, traj)
        for attempt in range(self.max_parse_retries + 1):
            resp = self.llm.complete(
                messages, temperature=0, response_format={"type": "json_object"}
            )
            try:
                return parse_verdict(resp.content)
            except (ValueError, ValidationError) as exc:
                if attempt == self.max_parse_retries:
                    raise
                messages = [
                    *messages,
                    {"role": "assistant", "content": resp.content or ""},
                    {
                        "role": "user",
                        "content": f"Invalid reply ({exc}). Reply with the JSON "
                        "object only, score an integer from 1 to 5.",
                    },
                ]
        raise AssertionError("unreachable")  # pragma: no cover

    def grade(self, case: Case, traj: Trajectory) -> GradeResult | None:
        if case.judge is None:
            return None
        v = self.verdict(case, traj)
        return result(self.name, v.score >= case.judge.min_score, v.reason, float(v.score))
