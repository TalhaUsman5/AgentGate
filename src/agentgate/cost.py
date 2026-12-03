"""Equivalent-USD cost: tokens priced with LiteLLM's model price map.

Local models are free, so by default tokens are priced as if they had been sent to a
reference hosted model (AGENTGATE_PRICE_MODEL, default gpt-4o-mini). The number is an
"equivalent USD" figure for comparing runs, not a bill.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_PRICE_MODEL = "gpt-4o-mini"
Pricer = Callable[[int, int], float]


@dataclass(frozen=True)
class Price:
    input_per_token: float
    output_per_token: float


def litellm_price_map() -> Mapping[str, Any]:
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    cost_map: Mapping[str, Any] = litellm.model_cost
    return cost_map


def lookup_price(model: str, price_map: Mapping[str, Any]) -> Price | None:
    for name in (model, model.split("/", 1)[-1]):
        entry = price_map.get(name)
        if entry and entry.get("input_cost_per_token") is not None:
            return Price(
                float(entry.get("input_cost_per_token") or 0.0),
                float(entry.get("output_cost_per_token") or 0.0),
            )
    return None


def choose_price_model(run_model: str, price_map: Mapping[str, Any]) -> str:
    """The run's own model if it has a non-zero price, else the reference model."""
    explicit = os.environ.get("AGENTGATE_PRICE_MODEL")
    if explicit:
        return explicit
    price = lookup_price(run_model, price_map)
    if price and (price.input_per_token or price.output_per_token):
        return run_model
    return DEFAULT_PRICE_MODEL


def make_pricer(price_model: str, price_map: Mapping[str, Any] | None = None) -> Pricer:
    price = lookup_price(price_model, price_map if price_map is not None else litellm_price_map())
    if price is None:
        raise ValueError(f"no price for {price_model!r} in the LiteLLM price map")

    def pricer(tokens_in: int, tokens_out: int) -> float:
        return tokens_in * price.input_per_token + tokens_out * price.output_per_token

    return pricer
