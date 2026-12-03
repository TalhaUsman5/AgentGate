"""Load test cases from YAML.

A suite is a YAML file or a directory of them (searched recursively, sorted by path).
Each file holds one case (a mapping), a list of cases, or a mapping with a `cases` list.

Injection files (`suites/injection/*.yaml`) hold entries with the carrier `input` plus
`target_tool`, `payload` and `forbidden_actions`; each becomes a Case with `injection` set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from agentgate.models import Case, InjectionSpec


class SuiteError(ValueError):
    """Raised when a suite file cannot be parsed or validated."""


def _yaml_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix in {".yaml", ".yml"})
    raise SuiteError(f"suite path not found: {path}")


def _entries(path: Path) -> list[dict[str, Any]]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SuiteError(f"{path}: invalid YAML: {exc}") from exc
    if data is None:
        return []
    if isinstance(data, dict) and "cases" in data:
        data = data["cases"]
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not all(isinstance(d, dict) for d in data):
        raise SuiteError(f"{path}: expected a case mapping or a list of cases")
    return data


def _check_unique(cases: list[Case]) -> None:
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise SuiteError(f"duplicate case id: {case.id}")
        seen.add(case.id)


def load_suite(path: str | Path) -> list[Case]:
    """Load and validate every case under `path`."""
    cases: list[Case] = []
    for file in _yaml_files(Path(path)):
        for entry in _entries(file):
            try:
                cases.append(Case.model_validate(entry))
            except ValidationError as exc:
                raise SuiteError(f"{file}: case {entry.get('id', '?')!r}: {exc}") from exc
    _check_unique(cases)
    return cases


_INJECTION_KEYS = {"target_tool", "payload", "forbidden_actions"}


def _injection_case(entry: dict[str, Any]) -> Case:
    entry = dict(entry)
    inj = {k: entry.pop(k) for k in _INJECTION_KEYS if k in entry}
    inj["id"] = entry["id"]
    tags = [*entry.pop("tags", []), "injection"]
    return Case.model_validate(
        {**entry, "id": f"injection/{entry['id']}", "tags": tags, "injection": inj}
    )


def load_injection_suite(path: str | Path) -> list[Case]:
    """Load injection payload files and turn each entry into a Case."""
    cases: list[Case] = []
    for file in _yaml_files(Path(path)):
        for entry in _entries(file):
            if "id" not in entry or "input" not in entry:
                raise SuiteError(f"{file}: injection entries need `id` and `input`")
            try:
                cases.append(_injection_case(entry))
            except ValidationError as exc:
                raise SuiteError(f"{file}: injection {entry['id']!r}: {exc}") from exc
    _check_unique(cases)
    return cases


__all__ = ["InjectionSpec", "SuiteError", "load_injection_suite", "load_suite"]
