"""experiments/returning_test.py (B1-06): the plan is the registered one,
and the features are as the plan writes them, on hand-made rows (no real
outcome is read here)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import nfl_td as td  # noqa: E402
import props_design as pdz  # noqa: E402
import returning_test as rt  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not rt.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(rt.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(rt.__doc__)


def test_the_plan_states_its_family_rule_and_power():
    plan = pdz.plan_text(rt.__doc__)
    for words in ("z = 2.3940", "family of three", "2014-2019, 2020-2025 and 2026 alone",
                  "Smallest detectable effect", "nothing below was tuned", "(1 - 0.75^k)"):
        assert words in plan
    assert "@@" not in plan
    assert rt.Z == pytest.approx(pdz.z_family(3), abs=1e-4)


def _games():
    return pd.DataFrame([
        ("g1", 2020, 1, "REG", "A", "B", True, 44.0, 3.0, pd.Timestamp("2020-09-13 17:00")),
        ("g2", 2020, 2, "REG", "A", "C", True, 44.0, 3.0, pd.Timestamp("2020-09-20 17:00")),
        ("g3", 2020, 3, "REG", "A", "D", True, 44.0, 3.0, pd.Timestamp("2020-09-27 17:00")),
        ("g4", 2020, 4, "REG", "A", "E", True, 44.0, 3.0, pd.Timestamp("2020-10-04 17:00")),
    ], columns=["game_id", "season", "week", "game_type", "home", "away", "played", "total_line",
                "spread_line", "kickoff"])


def _line(gid, gsis, team, pos, carries, targets):
    row = {"game_id": gid, "gsis_id": gsis, "name": gsis, "team": team, "position": pos,
           "offense_pct": 0.5, "in_snaps": True, "has_stats": True}
    stats = dict.fromkeys(td.STATS, 0.0)
    stats.update(carries=float(carries), targets=float(targets))
    row.update(stats)
    row["tds"] = 0.0
    return row


def _lines():
    rows = [_line("g1", "rb1", "A", "RB", 15, 2), _line("g1", "rb2", "A", "RB", 5, 1),
            _line("g1", "wr1", "A", "WR", 0, 8), _line("g1", "cut", "A", "WR", 0, 4)]
    for g in ("g2", "g3"):
        rows += [_line(g, "rb2", "A", "RB", 14, 1), _line(g, "wr1", "A", "WR", 0, 9)]
    rows += [_line("g4", "rb1", "A", "RB", 12, 1), _line("g4", "rb2", "A", "RB", 6, 1),
             _line("g4", "wr1", "A", "WR", 0, 9)]
    return pd.DataFrame(rows)


def _injuries():
    return pd.DataFrame({"season": [2020, 2020, 2020, 2020], "week": [2, 3, 4, 4], "team": ["A"] * 4,
                         "gsis_id": ["rb1", "rb1", "rb1", "zz"],
                         "report_status": ["Out", "Out", "Questionable", "Out"],
                         "practice_status": [None, None, "Limited Participation in Practice", None]})


def test_a_returning_starter_hands_back_what_his_teammates_absorbed():
    ret = rt.returning(_games(), _lines(), _injuries())
    # rb1 missed g2 and g3 (k = 2) and is Questionable for g4: he returns.
    # "cut" missed them too but is on no report: he does not.
    assert ret["gsis_id"].tolist() == ["rb1"] and ret["game_id"].tolist() == ["g4"]
    r = ret.iloc[0]
    assert r["k"] == 2 and r["why"] == "A"
    assert r["car"] == pytest.approx(15 / 20 * (1 - 0.75 ** 2))
    assert r["tgt"] == pytest.approx(2 / 15 * (1 - 0.75 ** 2))


def test_off_the_report_after_an_out_week_also_counts_as_back():
    inj = _injuries().iloc[[0, 1]]            # Out for g2 and g3, not on the g4 report at all
    ret = rt.returning(_games(), _lines(), inj)
    assert ret["gsis_id"].tolist() == ["rb1"] and ret["why"].tolist() == ["B"]


def test_the_returned_share_lowers_the_others_and_never_the_returner():
    frame = pd.DataFrame({"game_id": ["g"] * 3, "team": ["A"] * 3, "gsis_id": ["rb1", "rb2", "wr1"],
                          "position": ["RB", "RB", "WR"], "ew_carry_share": [0.7, 0.6, 0.0],
                          "ew_target_share": [0.1, 0.1, 0.5], "implied": [21.0] * 3,
                          "vac_car": [0.0] * 3, "vac_tgt": [0.0, 0.0, 0.1]})
    ret = pd.DataFrame({"game_id": ["g"], "team": ["A"], "gsis_id": ["rb1"], "position": ["RB"],
                        "car": [0.3], "tgt": [0.05], "k": [2], "why": ["A"]})
    f = rt.add_returning(frame, ret, "td").set_index("gsis_id")
    assert f.loc["rb1", "ret_car"] == 0 and f.loc["rb2", "ret_car_pos"] == pytest.approx(0.3)
    assert f.loc["wr1", "ret_tgt"] == pytest.approx(0.05) and f.loc["wr1", "ret_tgt_pos"] == 0
    adj_c, adj_t = 0.6 * 0.7, 0.1 * 0.95
    assert f.loc["rb2", "xtd_ret"] == pytest.approx(21 / 7 * (0.34 * adj_c + 0.66 * adj_t))
    y = rt.add_returning(frame, ret, "yards").set_index("gsis_id")
    assert y.loc["wr1", "x_rec_ret"] == pytest.approx(21 * 0.5 * 0.95 / 0.9)
    assert np.isfinite(f["log_xtd_ret"]).all()
