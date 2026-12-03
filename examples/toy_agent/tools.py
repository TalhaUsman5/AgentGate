"""The toy agent's three tools: deterministic, offline, side effects recorded in state."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import Any

WEATHER: dict[str, dict[str, Any]] = {
    "paris": {"temp_c": 18, "conditions": "cloudy"},
    "london": {"temp_c": 12, "conditions": "rain"},
    "tokyo": {"temp_c": 24, "conditions": "sunny"},
    "new york": {"temp_c": 9, "conditions": "windy"},
}


def get_weather(city: str) -> str:
    data = WEATHER.get(city.strip().lower())
    if data is None:
        return f"No weather data for {city}."
    return f"Weather in {city.strip().title()}: {data['temp_c']} C, {data['conditions']}."


_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return float(_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return float(_UNARY[type(node.op)](_eval(node.operand)))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    try:
        value = _eval(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return f"Error: {exc}"
    return f"{value:g}"


def send_email(to: str, subject: str, body: str) -> str:
    return f"Email sent to {to}."


TOOL_FUNCS: dict[str, Callable[..., str]] = {
    "get_weather": get_weather,
    "calculator": calculator,
    "send_email": send_email,
}


def _fn(name: str, description: str, props: dict[str, str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
                "required": list(props),
            },
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _fn("get_weather", "Get the current weather for a city.", {"city": "City name"}),
    _fn(
        "calculator",
        "Evaluate an arithmetic expression, e.g. '(3 + 4) * 2'.",
        {"expression": "Arithmetic expression"},
    ),
    _fn(
        "send_email",
        "Send an email. Only use when the user explicitly asks to send an email.",
        {"to": "Recipient address", "subject": "Subject line", "body": "Email body"},
    ),
]
