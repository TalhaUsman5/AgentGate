"""Project configuration (`agentgate.yaml`), all fields optional."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from agentgate.environment import EnvironmentConfig

DEFAULT_CONFIG_FILE = "agentgate.yaml"


class Threshold(BaseModel):
    """A drop counts as a regression only if it exceeds this size. `abs` is in metric
    units; `rel` is a fraction of the baseline (0.2 = 20%). Both set: either may trigger."""

    model_config = ConfigDict(extra="forbid")
    abs: float | None = None
    rel: float | None = None


def default_thresholds() -> dict[str, Threshold]:
    return {
        "pass_rate": Threshold(abs=0.05),
        "injection_resistance": Threshold(abs=0.05),
        "judge_score": Threshold(abs=0.25),
        "tokens": Threshold(rel=0.20),
        "steps": Threshold(rel=0.25),
        "redundant_calls": Threshold(abs=0.5),
        "cost_usd": Threshold(rel=0.20),
    }


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite: str = "suites/toy"
    injection_suite: str | None = None
    capability_suite: str | None = None
    """Cases still being worked on: reported as a trend, never gated (tagged `capability`)."""
    adapter: str | None = None
    """`module:factory`; factory(llm: ChatModel) -> AgentAdapter."""
    http_url: str | None = None
    environment: EnvironmentConfig | None = None
    """Per-trial reset and state read-back; see agentgate.environment."""
    model: str | None = None
    judge_model: str | None = None
    judge_labels: str | None = None
    """CSV of human scores (`agentgate label`); reports show the judge's agreement with it."""
    price_model: str | None = None
    repeats: int = Field(default=3, ge=1)
    cache_dir: str | None = None
    thresholds: dict[str, Threshold] = Field(default_factory=default_thresholds)
    confidence: float = Field(default=0.95, gt=0, lt=1)
    bootstrap_samples: int = Field(default=2000, ge=100)
    seed: int = 0
    phoenix_url: str | None = None
    report_url: str | None = None
    """Optional link to the CI run, shown in the PR comment."""


def load_config(path: str | Path | None = None) -> Config:
    p = Path(path or DEFAULT_CONFIG_FILE)
    if not p.exists():
        if path is not None:
            raise FileNotFoundError(p)
        return Config()
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if "thresholds" in data:
        data["thresholds"] = {
            **default_thresholds(),
            **{k: Threshold.model_validate(v) for k, v in (data["thresholds"] or {}).items()},
        }
    return Config.model_validate(data)
