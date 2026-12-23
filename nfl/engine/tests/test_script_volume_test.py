"""experiments/script_volume_test.py (B1-13): the plan is the registered
one, and stage 1 reads only earlier games and seasons, on hand-made rows
(no real outcome is read here)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import props_design as pdz  # noqa: E402
import script_volume_test as sv  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not sv.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(sv.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(sv.__doc__)


def test_the_plan_states_its_family_rule_and_power():
    plan = pdz.plan_text(sv.__doc__)
    for words in ("z = 2.3940", "family of three", "2014-2019, 2020-2025 and 2026 alone",
                  "Smallest detectable effect", "Nothing below was tuned"):
        assert words in plan
    assert "@@" not in plan


def _games():
    return pd.DataFrame({"game_id": ["a", "b", "c"], "season": [2006, 2006, 2007],
                         "kickoff": pd.to_datetime(["2006-09-10", "2006-09-17", "2007-09-09"], utc=True),
                         "home": ["X", "X", "X"], "away": ["Y", "Z", "Y"],
                         "total_line": [44.0, 40.0, None], "spread_line": [3.0, -7.0, 1.0]})


def test_the_team_habit_reads_only_earlier_games_and_halves_at_a_new_season():
    appr = pd.DataFrame({"game_id": ["a", "b"], "team": ["X", "X"], "rush_plays": [30, 20],
                         "pass_plays": [35, 45], "neutral_proe": [0.1, -0.05]})
    tg = sv.team_games(_games(), appr).set_index(["game_id", "team"])
    assert tg.loc[("a", "X"), "proe"] == 0                                   # nothing before
    assert tg.loc[("b", "X"), "proe"] == pytest.approx(0.1 / (1 + 2))
    s, n = 0.75 * 0.1 - 0.05, 0.75 + 1
    assert tg.loc[("c", "X"), "proe"] == pytest.approx(0.5 * s / (0.5 * n + 2))
    assert tg.loc[("b", "X"), "margin"] == pytest.approx(-7.0) and tg.loc[("b", "X"), "total"] == 40
    assert tg.loc[("c", "X"), "total"] == pytest.approx(2 * sv.nt.DEFAULT_IMPLIED)   # a missing line
    assert np.isnan(tg.loc[("a", "Y"), "runs"])


def test_a_season_is_projected_only_from_seasons_before_it():
    tg = pd.DataFrame({"game_id": list("abcdefgh"), "team": ["T"] * 8, "season": [2006] * 6 + [2007] * 2,
                       "margin": [0, 1, 2, 3, 4, 5, 1, 2], "total": [40, 42, 44, 46, 41, 43, 44, 44],
                       "home": [1, 0, 1, 0, 1, 0, 1, 0], "proe": [0, .01, -.01, .02, 0, .03, 0, 0],
                       "runs": [20, 22, 24, 26, 21, 25, 999, 999], "dropbacks": [40] * 6 + [999, 999]})
    v = sv.expected_volume(tg).set_index("game_id")
    assert v.loc[list("abcdef"), "e_runs"].isna().all()           # 2006 has no earlier season
    assert v.loc["g", "e_runs"] < 100 and v.loc["g", "e_dropbacks"] == pytest.approx(40)
