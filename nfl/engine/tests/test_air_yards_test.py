"""experiments/air_yards_test.py (B1-20): the plan is the registered one,
and the features are as the plan writes them, on hand-made lines (no real
outcome is read here)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import air_yards_test as at  # noqa: E402
import props_design as pdz  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not at.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(at.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(at.__doc__)


def test_the_plan_states_its_family_rule_and_power():
    plan = pdz.plan_text(at.__doc__)
    for words in ("z = 2.2414", "family of two", "2014-2019, 2020-2025 and 2026 alone",
                  "Smallest detectable effect", "Nothing below\n  was tuned", "from 2009 on"):
        assert words in plan
    assert "@@" not in plan
    assert at.Z == pytest.approx(pdz.z_family(2), abs=1e-4)


def _games():
    return pd.DataFrame({"game_id": ["g1", "g2", "g3"], "season": [2010, 2010, 2010],
                         "home": ["A", "A", "A"], "away": ["B", "B", "B"], "played": [True, True, False]})


def _pg():
    return pd.DataFrame({"game_id": ["g1", "g1", "g1", "g2", "g2"], "player_id": ["w", "t", "q", "w", "q"],
                         "season": [2010] * 5, "team": ["A"] * 5, "position": ["WR", "TE", "QB", "WR", "QB"],
                         "targets": [10.0, 5.0, 0.0, 8.0, 0.0], "receptions": [6.0, 4.0, 0.0, 5.0, 0.0],
                         "attempts": [0.0, 0.0, 30.0, 0.0, 25.0]})


def _air():
    return pd.DataFrame({"game_id": ["g1", "g1", "g1", "g2", "g2"], "player_id": ["w", "t", "q", "w", "q"],
                         "receiving_air_yards": [120.0, 30.0, 0.0, 80.0, 0.0],
                         "receiving_yards_after_catch": [24.0, 20.0, 0.0, 10.0, 0.0],
                         "passing_air_yards": [0.0, 0.0, 240.0, 0.0, 150.0]})


def test_each_game_reads_only_the_games_before_it():
    wanted = {"g1": ["w"], "g2": ["w", "t"], "g3": ["w", "q"]}
    rows, teams, _, _, pri = at.states(_games(), _pg(), _air(), wanted)
    # nothing before g1: the priors
    assert rows[("g1", "w")] == at._Air().read(pri)
    assert teams[("g1", "A")] == pri["team"]
    # before g2: one game, his share of the team's air yards 120 / 150
    ew, sw, adot, yac, _ = rows[("g2", "w")]
    assert ew == pytest.approx(0.8) and sw == pytest.approx(0.8)
    a, y = pri["WR"]
    assert adot == pytest.approx((120 + 40 * a) / (10 + 40))
    assert yac == pytest.approx((24 + 40 * y) / (6 + 40))
    assert teams[("g2", "A")] == pytest.approx(240 / 30)
    # before g3 (not played): both games folded
    w = rows[("g3", "w")]
    assert w[2] == pytest.approx((0.95 * 120 + 80 + 40 * a) / (0.95 * 10 + 8 + 40))
    assert rows[("g3", "q")][4] == pytest.approx((0.95 * 240 + 150 + 40 * pri["pass"]) / (0.95 * 30 + 25 + 40))
    assert teams[("g3", "A")] == pytest.approx(240 / 30 + (0.25 / (0.75 * 0.25 + 0.25)) * (150 / 25 - 240 / 30))
