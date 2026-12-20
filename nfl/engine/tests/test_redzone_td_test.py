"""experiments/redzone_td_test.py: red-zone usage in the TD model, pre-registered.

These check, without fitting anything, that the plan and inputs registered
are the ones on file, and that the rule and the choice are applied as
written."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import redzone_td_test as rt  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    registered = json.loads(rt.PLAN_FILE.read_text())
    assert registered["sha256"] == rt.plan_sha256()
    assert set(registered["inputs"]) == set(rt.INPUTS)


def test_the_plan_states_what_was_seen_and_the_level():
    plan = rt.plan_text()
    for words in ("NOT blind", "never been scored", "z = 2.2414", "1 - 0.05/2", "mean <= 0",
                  "to 1e-6", "kickoff before\n  2026-12-20T00:00Z"):
        assert words in plan
    assert rt.Z == pytest.approx(2.2414, abs=1e-4)


def test_the_rule_needs_the_pooled_bound_below_zero_and_2026_not_worse():
    assert rt.rule({"diff": -0.0010, "se_game": 0.0004}, {"diff": -0.0001})["pass"]
    assert not rt.rule({"diff": -0.0010, "se_game": 0.0005}, {"diff": -0.0001})["pass"]   # bound +0.00012
    assert not rt.rule({"diff": -0.0010, "se_game": 0.0001}, {"diff": 0.00001})["pass"]   # 2026 worse


def test_the_choice_ships_the_lower_pooled_mean_of_those_that_pass():
    r = lambda d, ok: {"pooled": {"diff": d}, "rule": {"pass": ok}}
    assert rt.choose({"player_rz": r(-0.001, True), "coach": r(-0.002, True)})["ship"] == "coach"
    assert rt.choose({"player_rz": r(-0.001, True), "coach": r(-0.002, False)})["ship"] == "player_rz"
    assert rt.choose({"player_rz": r(-0.001, False), "coach": r(-0.002, False)})["ship"] is None


def test_main_never_overwrites_a_result(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    out.write_text("{}")
    monkeypatch.setattr(rt, "OUT", out)
    monkeypatch.setattr(rt, "run", lambda: pytest.fail("ran over a result"))
    assert rt.main([]) == 1 and out.read_text() == "{}"
