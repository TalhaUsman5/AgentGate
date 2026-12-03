"""shields.io endpoint badge JSON (https://shields.io/badges/endpoint-badge)."""

from __future__ import annotations

from typing import Any

from agentgate.models import RunResults


def badge_color(pass_rate: float) -> str:
    if pass_rate >= 0.9:
        return "brightgreen"
    if pass_rate >= 0.75:
        return "yellow"
    if pass_rate >= 0.5:
        return "orange"
    return "red"


def badge(results: RunResults, regressed: bool = False) -> dict[str, Any]:
    rate = results.metrics.get("pass_rate", 0.0)
    message = f"{rate:.0%} pass"
    if regressed:
        message += " · regression"
    return {
        "schemaVersion": 1,
        "label": "agentgate",
        "message": message,
        "color": "red" if regressed else badge_color(rate),
    }
