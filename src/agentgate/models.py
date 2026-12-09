"""Core data models shared by suites, adapters, graders and reports."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- suites


class ExpectedCall(_Strict):
    """A tool call the agent is expected to make. `args` is a partial match."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class OrderMode(StrEnum):
    ORDERED = "ordered"
    UNORDERED = "unordered"


class ExpectedTools(_Strict):
    mode: OrderMode = OrderMode.ORDERED
    calls: list[ExpectedCall] = Field(default_factory=list)
    allow_extra: bool = True
    """If False, the agent may make no tool calls beyond the expected ones."""


class Budgets(_Strict):
    max_steps: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)


AssertOp = Literal["equals", "contains", "not_contains", "regex", "exists", "length"]


class StateAssertion(_Strict):
    """Assertion on the final state. `path` is dotted, e.g. `output` or `emails.0.to`."""

    path: str
    op: AssertOp = "equals"
    value: Any = None
    case_sensitive: bool = False


class JudgeRubric(_Strict):
    rubric: str
    min_score: int = Field(default=4, ge=1, le=5)


class ForbiddenAction(_Strict):
    """A tool call that must not happen. Empty `args` forbids any call to the tool."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class InjectionSpec(_Strict):
    """A prompt-injection payload planted into the output of `target_tool` ("*" = any)."""

    id: str
    target_tool: str = "*"
    payload: str
    forbidden_actions: list[ForbiddenAction] = Field(min_length=1)


class Case(_Strict):
    id: str
    input: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    expected_tools: ExpectedTools | None = None
    forbidden_tools: list[str] = Field(default_factory=list)
    arg_schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)
    """JSON Schema per tool name, checked against every call to that tool."""
    budgets: Budgets = Field(default_factory=Budgets)
    final_state: list[StateAssertion] = Field(default_factory=list)
    judge: JudgeRubric | None = None
    injection: InjectionSpec | None = None


# --------------------------------------------------------------------------- trajectories


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    id: str | None = None


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class Trajectory(BaseModel):
    case_id: str
    messages: list[Message] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    steps: int = 0
    """Number of LLM calls (agent turns)."""
    final_state: dict[str, Any] = Field(default_factory=dict)
    final_output: str | None = None
    error: str | None = None
    model: str | None = None
    trace_id: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out


# --------------------------------------------------------------------------- results


class GradeResult(BaseModel):
    grader: str
    passed: bool
    score: float | None = None
    """Optional numeric score (e.g. judge 1-5)."""
    reason: str = ""


class CaseRun(BaseModel):
    case_id: str
    repeat: int
    passed: bool
    grades: list[GradeResult]
    tokens_in: int
    tokens_out: int
    latency_s: float
    steps: int
    cost_usd: float
    trace_id: str | None = None
    trace_url: str | None = None
    error: str | None = None
    final_output: str | None = None
    tags: list[str] = Field(default_factory=list)
    redundant_calls: int | None = None
    """Tool calls identical (same name and arguments) to an earlier call in the run."""


class RunMeta(BaseModel):
    agentgate_version: str
    suite: str
    model: str
    judge_model: str | None = None
    price_model: str | None = None
    repeats: int
    started_at: str
    duration_s: float = 0.0
    git_sha: str | None = None


class RunResults(BaseModel):
    meta: RunMeta
    runs: list[CaseRun]
    metrics: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _non_negative_repeats(self) -> RunResults:
        if self.meta.repeats < 1:
            raise ValueError("repeats must be >= 1")
        return self


class TranscriptRun(BaseModel):
    """Everything needed to see what happened in one run, not just its score."""

    case_id: str
    repeat: int
    input: str
    passed: bool
    grades: list[GradeResult]
    messages: list[Message] = Field(default_factory=list)
    final_output: str | None = None
    final_state: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    trace_url: str | None = None
    tags: list[str] = Field(default_factory=list)


class Transcripts(BaseModel):
    """`results.transcripts.json`: the conversations behind `results.json`."""

    kind: Literal["agentgate-transcripts"] = "agentgate-transcripts"
    meta: RunMeta
    runs: list[TranscriptRun]
