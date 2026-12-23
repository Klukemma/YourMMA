"""experiments/opp_defense_test.py (A1-13): the plan is the registered one,
and the opponent's out weights are as the plan writes them, on hand-made
rows (no real outcome is read here)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import opp_defense_test as od  # noqa: E402
import props_design as pdz  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not od.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(od.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(od.__doc__)


def test_the_plan_states_its_family_rule_and_power():
    plan = pdz.plan_text(od.__doc__)
    for words in ("z = 2.3940", "family of three", "2014-2019, 2020-2025 and 2026 alone",
                  "Smallest detectable effect", "Nothing below was tuned", "not done"):
        assert words in plan
    assert "@@" not in plan


def test_an_out_defender_weighs_his_recent_share_faded_by_the_games_he_missed():
    games = pd.DataFrame({"game_id": ["g1", "g2", "g3", "g4"], "season": [2020] * 4, "week": [1, 2, 3, 4],
                          "home": ["D", "D", "D", "D"], "away": ["X", "Y", "Z", "W"],
                          "played": [True, True, True, False]})
    snaps = pd.DataFrame({"game_id": ["g1", "g1"], "pfr_player_id": ["cb", "lb"], "position": ["CB", "LB"],
                          "team": ["D", "D"], "defense_pct": [0.8, 0.6]})
    ids = pd.DataFrame({"pfr_id": ["cb", "lb"], "gsis_id": ["G-cb", "G-lb"]})
    inj = pd.DataFrame({"season": [2020, 2020, 2020], "week": [2, 4, 4], "team": ["D", "D", "D"],
                        "gsis_id": ["G-cb", "G-cb", "G-lb"], "report_status": ["Out", "Doubtful", "Questionable"]})
    rows = od.defense_out(games, snaps, inj, ids)
    assert rows[("g1", "D")] == (0.0, 0.0)                    # nothing known before his first game
    assert rows[("g2", "D")] == (pytest.approx(0.8), 0.0)      # out the game after: k = 0
    db, f7 = rows[("g4", "D")]
    assert db == pytest.approx(0.8 * 0.75 ** 2) and f7 == 0    # missed g2 and g3; Questionable does not count
    f = od.add_opp(pd.DataFrame({"game_id": ["g4"], "opponent": ["D"], "ew_target_share": [0.25],
                                 "ew_carry_share": [0.1]}), rows)
    assert f["opp_db_x_tgt"].iloc[0] == pytest.approx(0.8 * 0.5625 * 0.25)
