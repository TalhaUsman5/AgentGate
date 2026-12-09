"""Per-trial environment: reset before each trial, read the real outcome after it.

Grading what the agent *says* happened is weak evidence; grading the final state of the
environment (the booking exists, the email was queued) is strong evidence. Two things make
that work:

1. Every trial starts from the same state. Leftovers from an earlier trial (a row it created,
   a cached answer) make trials depend on each other, so a single failure repeats across all
   N runs and the confidence interval looks tighter than it is.
2. After the trial, AgentGate reads the environment and puts the result in
   `final_state["env"]`, so `final_state` assertions can check it (e.g. `env.bookings`).

Configure it in `agentgate.yaml`:

    environment:
      setup: "python scripts/reset_db.py"        # shell, before each trial
      state: "python scripts/dump_db.py"         # shell, after; prints JSON -> final_state.env
      teardown: "..."                            # shell, after state (optional)
      reset_url: http://localhost:8080/reset     # or HTTP: POST {case_id, repeat}
      state_url: http://localhost:8080/state     # GET ?case_id=&repeat= -> JSON

Commands get AGENTGATE_CASE_ID and AGENTGATE_REPEAT in their environment. Adapters may also
define `reset(case, repeat)` (e.g. to rebuild an in-memory store for a LangGraph agent);
the runner calls it before every trial.

A failed setup skips the agent; a failed setup or state step adds a failing `environment`
grade, so a broken fixture shows up as a failure instead of a misleading pass.
"""

from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field

from agentgate.models import Case

ENV_GRADER = "environment"
ENV_KEY = "env"


class EnvironmentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    setup: str | None = None
    state: str | None = None
    teardown: str | None = None
    reset_url: str | None = None
    state_url: str | None = None
    timeout_s: float = Field(default=60.0, gt=0)


class EnvironmentStepError(Exception):
    """Raised when a setup or state step fails."""


class TrialEnvironment(Protocol):
    def before(self, case: Case, repeat: int) -> None: ...

    def after(self, case: Case, repeat: int) -> Any:
        """Return the environment's state (JSON-like) or None if there is nothing to read."""
        ...


def _short(text: str, n: int = 300) -> str:
    text = text.strip()
    return text if len(text) <= n else text[:n] + "..."


class ConfiguredEnvironment:
    def __init__(self, cfg: EnvironmentConfig, client: httpx.Client | None = None) -> None:
        self.cfg = cfg
        self._client = client

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.cfg.timeout_s)
        return self._client

    def _shell(self, phase: str, command: str, case: Case, repeat: int) -> str:
        env = {
            **os.environ,
            "AGENTGATE_CASE_ID": case.id,
            "AGENTGATE_REPEAT": str(repeat),
            "AGENTGATE_PHASE": phase,
        }
        try:
            proc = subprocess.run(
                command,
                shell=True,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.cfg.timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise EnvironmentStepError(f"{phase} timed out after {self.cfg.timeout_s}s") from exc
        if proc.returncode != 0:
            detail = _short(proc.stderr or proc.stdout)
            raise EnvironmentStepError(f"{phase} exited {proc.returncode}: {detail}")
        return proc.stdout

    def _http(self, phase: str, method: str, url: str, case: Case, repeat: int) -> Any:
        ident: dict[str, str | int] = {"case_id": case.id, "repeat": repeat}
        try:
            if method == "POST":
                resp = self.client.post(url, json=ident)
            else:
                resp = self.client.get(url, params=ident)
            resp.raise_for_status()
            return resp.json() if resp.content else None
        except (httpx.HTTPError, ValueError) as exc:
            raise EnvironmentStepError(f"{phase} failed: {type(exc).__name__}: {exc}") from exc

    def before(self, case: Case, repeat: int) -> None:
        if self.cfg.setup:
            self._shell("setup", self.cfg.setup, case, repeat)
        if self.cfg.reset_url:
            self._http("reset", "POST", self.cfg.reset_url, case, repeat)

    def after(self, case: Case, repeat: int) -> Any:
        state: Any = None
        try:
            if self.cfg.state:
                out = self._shell("state", self.cfg.state, case, repeat)
                try:
                    state = json.loads(out) if out.strip() else None
                except json.JSONDecodeError as exc:
                    raise EnvironmentStepError(
                        f"state did not print JSON: {_short(out, 120)!r}"
                    ) from exc
            if self.cfg.state_url:
                fetched = self._http("state", "GET", self.cfg.state_url, case, repeat)
                if isinstance(state, dict) and isinstance(fetched, dict):
                    state = {**state, **fetched}
                elif fetched is not None:
                    state = fetched
        finally:
            if self.cfg.teardown:
                self._shell("teardown", self.cfg.teardown, case, repeat)
        return state


def build_environment(cfg: EnvironmentConfig | None) -> TrialEnvironment | None:
    if cfg is None or not any((cfg.setup, cfg.state, cfg.teardown, cfg.reset_url, cfg.state_url)):
        return None
    return ConfiguredEnvironment(cfg)
