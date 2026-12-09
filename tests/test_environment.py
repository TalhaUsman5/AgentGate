"""Per-trial environment: reset before each trial, real state read back after it."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx

from agentgate.config import Config
from agentgate.environment import (
    ENV_GRADER,
    ConfiguredEnvironment,
    EnvironmentConfig,
    build_environment,
)
from agentgate.graders.deterministic import deterministic_graders
from agentgate.models import Case, Trajectory
from agentgate.runner import new_meta, run_suite

CASE = Case.model_validate(
    {
        "id": "book",
        "input": "Book a table for 2",
        # The agent says "booked" either way; only the database knows if exactly one exists.
        "final_state": [{"path": "env.bookings", "op": "length", "value": 1}],
    }
)


class BookingAgent:
    """Appends a booking to a JSON 'database' file, like a real tool with side effects."""

    def __init__(self, db: Path) -> None:
        self.db = db
        self.resets: list[tuple[str, int]] = []

    def reset(self, case: Case, repeat: int) -> None:
        self.resets.append((case.id, repeat))

    def run(self, case: Case, *, repeat: int = 0) -> Trajectory:
        rows = json.loads(self.db.read_text()) if self.db.exists() else []
        rows.append({"party": 2, "repeat": repeat})
        self.db.write_text(json.dumps(rows))
        return Trajectory(case_id=case.id, final_output="Booked!", final_state={"output": "ok"})


def _script(tmp: Path, name: str, body: str) -> str:
    path = tmp / name
    path.write_text(body, encoding="utf-8")
    return f'"{sys.executable}" "{path}"'


def _commands(tmp: Path, db: Path) -> EnvironmentConfig:
    setup = _script(
        tmp, "setup.py", f"from pathlib import Path\nPath({str(db)!r}).write_text('[]')\n"
    )
    state = _script(
        tmp,
        "state.py",
        "import json, os\nfrom pathlib import Path\n"
        f"rows = json.loads(Path({str(db)!r}).read_text())\n"
        "print(json.dumps({'bookings': rows, 'case': os.environ['AGENTGATE_CASE_ID'],"
        " 'repeat': int(os.environ['AGENTGATE_REPEAT'])}))\n",
    )
    return EnvironmentConfig(setup=setup, state=state)


def _run(agent: Any, env: EnvironmentConfig | None, repeats: int = 3) -> Any:
    return run_suite(
        [CASE],
        agent,
        deterministic_graders(),
        meta=new_meta("s", "m", repeats, None, None),
        pricer=lambda i, o: 0.0,
        env=build_environment(env),
    )


def test_without_reset_trials_leak_into_each_other(tmp_path: Path) -> None:
    db = tmp_path / "db.json"
    cfg = _commands(tmp_path, db)
    state_only = EnvironmentConfig(state=cfg.state)
    db.write_text("[]")
    results = _run(BookingAgent(db), state_only)
    # Trial 1 sees its own booking; trials 2 and 3 also see the leftovers.
    assert [r.passed for r in results.runs] == [True, False, False]


def test_reset_makes_trials_independent_and_state_is_graded(tmp_path: Path) -> None:
    db = tmp_path / "db.json"
    agent = BookingAgent(db)
    results = _run(agent, _commands(tmp_path, db))
    assert [r.passed for r in results.runs] == [True, True, True]
    assert agent.resets == [("book", 0), ("book", 1), ("book", 2)]
    assert not any(g.grader == ENV_GRADER for r in results.runs for g in r.grades)


def test_state_env_vars_reach_the_command(tmp_path: Path) -> None:
    db = tmp_path / "db.json"
    env = ConfiguredEnvironment(_commands(tmp_path, db))
    env.before(CASE, 4)
    assert env.after(CASE, 4) == {"bookings": [], "case": "book", "repeat": 4}


def test_failed_setup_skips_agent_and_fails_trial(tmp_path: Path) -> None:
    db = tmp_path / "db.json"
    bad = _script(
        tmp_path, "bad.py", "import sys\nprint('db down', file=sys.stderr)\nsys.exit(3)\n"
    )
    results = _run(BookingAgent(db), EnvironmentConfig(setup=bad), repeats=1)
    run = results.runs[0]
    assert not run.passed and not db.exists()
    assert [g.grader for g in run.grades] == [ENV_GRADER]
    assert "setup exited 3: db down" in run.grades[0].reason


def test_state_that_is_not_json_fails_trial(tmp_path: Path) -> None:
    db = tmp_path / "db.json"
    noise = _script(tmp_path, "noise.py", "print('hello')\n")
    run = _run(BookingAgent(db), EnvironmentConfig(state=noise), repeats=1).runs[0]
    assert not run.passed
    env_grade = next(g for g in run.grades if g.grader == ENV_GRADER)
    assert "did not print JSON" in env_grade.reason


def test_http_reset_and_state() -> None:
    calls: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, str(req.url)))
        if req.url.path == "/reset":
            assert json.loads(req.content) == {"case_id": "book", "repeat": 1}
            return httpx.Response(204)
        return httpx.Response(200, json={"bookings": [{"party": 2}]})

    env = ConfiguredEnvironment(
        EnvironmentConfig(reset_url="http://env/reset", state_url="http://env/state"),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    env.before(CASE, 1)
    assert env.after(CASE, 1) == {"bookings": [{"party": 2}]}
    assert calls == [
        ("POST", "http://env/reset"),
        ("GET", "http://env/state?case_id=book&repeat=1"),
    ]


def test_teardown_runs_even_when_state_fails(tmp_path: Path) -> None:
    marker = tmp_path / "torn_down"
    teardown = _script(
        tmp_path, "td.py", f"from pathlib import Path\nPath({str(marker)!r}).write_text('x')\n"
    )
    bad = _script(tmp_path, "bad.py", "import sys\nsys.exit(1)\n")
    run = _run(
        BookingAgent(tmp_path / "db.json"),
        EnvironmentConfig(state=bad, teardown=teardown),
        repeats=1,
    ).runs[0]
    assert not run.passed and marker.exists()


def test_config_parses_environment_and_empty_is_off() -> None:
    cfg = Config.model_validate({"environment": {"setup": "make reset", "timeout_s": 5}})
    assert cfg.environment is not None and cfg.environment.timeout_s == 5
    assert build_environment(cfg.environment) is not None
    assert build_environment(EnvironmentConfig()) is None
    assert build_environment(None) is None
