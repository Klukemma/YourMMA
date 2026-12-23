"""experiments/own_injury_test.py (B1-08 with C1-08): the plan is the
registered one, and the features are as the plan writes them, on hand-made
rows (no real outcome is read here)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import own_injury_test as ot  # noqa: E402
import props_design as pdz  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not ot.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(ot.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(ot.__doc__)


def test_the_plan_states_its_family_rule_and_power():
    plan = pdz.plan_text(ot.__doc__)
    for words in ("z = 2.4977", "family of four", "2014-2019, 2020-2025 and 2026 alone",
                  "Smallest detectable effect", "Nothing below was tuned", "(c) 2020-2025",
                  "kickoff + 4 hours"):
        assert words in plan
    assert "@@" not in plan
    assert ot.Z == pytest.approx(pdz.z_family(4), abs=1e-4)
    assert pdz.z_family(3) == pytest.approx(2.3940, abs=1e-4)


def test_the_report_line_takes_the_most_severe_status_and_the_least_practice():
    inj = pd.DataFrame({
        "season": [2020, 2020, 2020, 2020, 2015], "week": [3, 3, 3, 3, 2],
        "team": ["KC", "KC", "KC", "STL", "OAK"], "gsis_id": ["a", "a", "b", "c", "d"],
        "report_status": ["Questionable", "Doubtful", "Questionable", None, "Probable"],
        "practice_status": ["Full Participation in Practice", "Did Not Participate In Practice",
                            "Limited Participation in Practice", "Limited Participation in Practice", None]})
    r = ot.report_lines(inj).set_index("gsis_id")
    assert r.loc["a", ["inj_q", "inj_d", "inj_dnp", "inj_lp"]].tolist() == [0, 1, 1, 0]
    assert r.loc["b", ["inj_q", "inj_d", "inj_dnp", "inj_lp"]].tolist() == [1, 0, 0, 1]
    assert r.loc["c", "team"] == "LA" and r.loc["c", "inj_lp"] == 1 and r.loc["c", "inj_q"] == 0
    assert r.loc["d", "team"] == "LV" and r.loc["d", ["inj_q", "inj_d", "inj_dnp", "inj_lp"]].sum() == 0
    assert ot.q_lists(ot.report_lines(inj)) == {(2020, 3, "KC"): ["b"]}


def test_p_sit_reads_only_listings_final_four_hours_before_kickoff_in_the_same_era():
    k = pd.to_datetime(["2016-09-11T17:00Z", "2016-09-11T17:00Z", "2016-09-11T20:25Z",
                        "2016-09-18T17:00Z", "2015-12-27T18:00Z", "2015-12-27T18:00Z"])
    listed = pd.DataFrame({"kickoff": k, "practice": [1, 1, 1, 1, 1, 1], "era": [1, 1, 1, 1, 0, 0],
                           "known": [True, True, True, False, True, True],
                           "sat": [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]})
    p = ot.p_sit(listed)
    # 2016 week 1, 1 pm: nothing of its era is final; the prior is 2015's 1 of 2
    assert p[0] == pytest.approx((0 + 20 * 0.5) / 20)
    # 4:25 pm the same day: the 1 pm games are not final 4 hours before it
    assert p[2] == pytest.approx(p[0])
    # a week later: the three 2016 listings, both sat at 1 pm, the 4:25 played
    prior = (0 + 1 + 1 + 1 + 0) / 5
    assert p[3] == pytest.approx((2 + 20 * prior) / (3 + 20))


def test_questionable_teammates_count_at_p_sit_and_never_the_player_himself():
    frame = pd.DataFrame({"game_id": ["g", "g", "g"], "team": ["A", "A", "A"], "gsis_id": ["rb1", "rb2", "wr1"],
                          "position": ["RB", "RB", "WR"], "ew_carry_share": [0.6, 0.3, 0.0],
                          "ew_target_share": [0.1, 0.05, 0.3], "implied": [21.0, 21.0, 21.0],
                          "vac_car": [0.0, 0.0, 0.0], "vac_tgt": [0.0, 0.0, 0.0]})
    q = pd.DataFrame({"game_id": ["g"], "team": ["A"], "gsis_id": ["rb1"], "position": ["RB"],
                      "car": [0.6], "tgt": [0.1], "k": [0], "p_sit": [0.25]})
    f = ot.add_q(frame, q).set_index("gsis_id")
    assert f.loc["rb1", "qv_car"] == 0 and f.loc["rb1", "qv_car_pos"] == 0
    assert f.loc["rb2", "qv_car"] == pytest.approx(0.15) and f.loc["rb2", "qv_car_pos"] == pytest.approx(0.15)
    assert f.loc["wr1", "qv_tgt"] == pytest.approx(0.025) and f.loc["wr1", "qv_tgt_pos"] == 0
    adj = min(1, 0.3 / (1 - 0.15))
    want = 21 / 7 * (0.34 * adj + 0.66 * min(1, 0.05 / (1 - 0.025)))
    assert f.loc["rb2", "xtd_qv"] == pytest.approx(want)
    assert f.loc["rb2", "log_xtd_qv"] == pytest.approx(np.log(want + 0.01))


def test_own_tags_join_by_season_week_team_and_player():
    frame = pd.DataFrame({"season": [2020, 2020], "week": [3, 3], "team": ["KC", "KC"], "gsis_id": ["b", "z"]})
    lines = pd.DataFrame({"season": [2020], "week": [3], "team": ["KC"], "gsis_id": ["b"],
                          "inj_q": [1.0], "inj_d": [0.0], "inj_dnp": [0.0], "inj_lp": [1.0]})
    f = ot.add_own(frame, lines).set_index("gsis_id")
    assert f.loc["b", ot.OWN].tolist() == [1, 0, 0, 1] and f.loc["z", ot.OWN].tolist() == [0, 0, 0, 0]


def test_the_rule_needs_the_pooled_bound_and_every_part():
    parts = {"x": {"rows": 5, "diff": -0.1}, "y": {"rows": 5, "diff": 0.0}}
    assert pdz.rule({"diff": -0.3, "se_game": 0.1}, parts, 2.4977)["pass"]
    assert not pdz.rule({"diff": -0.2, "se_game": 0.1}, parts, 2.4977)["pass"]
    assert not pdz.rule({"diff": -0.3, "se_game": 0.1}, {**parts, "z": {"rows": 5, "diff": 0.01}}, 2.4977)["pass"]
