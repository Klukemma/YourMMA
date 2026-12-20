"""experiments/vacated_usage_test.py: who else is out, pre-registered. These
check the plan is the registered one and that the features are as the plan
writes them, on a hand-made schedule (no real outcome is read here)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import nfl_td as td  # noqa: E402
import vacated_usage_test as vt  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    assert json.loads(vt.PLAN_FILE.read_text())["sha256"] == vt.plan_sha256()


def test_the_plan_states_its_rule_and_what_was_seen():
    plan = vt.plan_text()
    for words in ("z = 2.3940", "family of three", "2014-2019, 2020-2025 and 2026 alone",
                  "Out or Doubtful", "0.75^k", "No vacated-usage feature has been built or scored",
                  "Nothing below was tuned", "to 1e-12"):
        assert words in plan
    assert vt.Z == pytest.approx(2.3940, abs=1e-4)


def _games():
    return pd.DataFrame([
        ("g1", 2020, 1, "REG", "A", "B", True, 44.0, 3.0, "2020-09-13T17:00:00Z"),
        ("g2", 2020, 2, "REG", "A", "C", True, 44.0, 3.0, "2020-09-20T17:00:00Z"),
        ("g3", 2020, 3, "REG", "A", "D", True, 44.0, 3.0, "2020-09-27T17:00:00Z"),
    ], columns=["game_id", "season", "week", "game_type", "home", "away", "played", "total_line",
                "spread_line", "kickoff"])


def _line(gid, gsis, team, pos, carries, targets, tds=0.0):
    row = {"game_id": gid, "gsis_id": gsis, "name": gsis, "team": team, "position": pos,
           "offense_pct": 0.5, "in_snaps": True, "has_stats": True}
    stats = dict.fromkeys(td.STATS, 0.0)
    stats.update(carries=float(carries), targets=float(targets), rushing_tds=float(tds),
                 scored=float(tds >= 1))
    row.update(stats)
    row["tds"] = float(tds)
    return row


def _lines(rb2_game2_carries=12):
    rows = [_line("g1", "rb1", "A", "RB", 15, 2), _line("g1", "rb2", "A", "RB", 5, 1),
            _line("g1", "wr1", "A", "WR", 0, 8), _line("g1", "b1", "B", "RB", 10, 0),
            _line("g2", "rb2", "A", "RB", rb2_game2_carries, 1), _line("g2", "wr1", "A", "WR", 0, 9),
            _line("g2", "c1", "C", "RB", 10, 0),
            _line("g3", "rb2", "A", "RB", 14, 2), _line("g3", "wr1", "A", "WR", 1, 7),
            _line("g3", "d1", "D", "RB", 10, 0)]
    return pd.DataFrame(rows)


OUTS = {(2020, 2, "A"): ["rb1", "wr1", "b1", "nobody"], (2020, 3, "A"): ["rb1"]}


def test_out_list_reads_out_and_doubtful_and_old_team_codes():
    inj = pd.DataFrame({"season": [2015, 2015, 2015, 2015], "week": [3, 3, 3, 3],
                        "team": ["STL", "STL", "OAK", "SD"], "gsis_id": ["a", "b", "c", "d"],
                        "report_status": ["Out", "Questionable", "Doubtful", None]})
    assert vt.out_lists(inj) == {(2015, 3, "LA"): ["a"], (2015, 3, "LV"): ["c"]}


def test_a_listed_player_counts_his_shares_weighted_by_games_missed():
    listed, shares = vt.vacated(_games(), _lines(), OUTS)
    g2 = listed[listed["game_id"] == "g2"].set_index("gsis_id")
    # b1 last played for B, "nobody" never played: neither counts for A
    assert sorted(g2.index) == ["rb1", "wr1"]
    assert g2.loc["rb1", "car"] == pytest.approx(15 / 20) and g2.loc["rb1", "tgt"] == pytest.approx(2 / 11)
    assert g2.loc["rb1", "k"] == 0
    g3 = listed[listed["game_id"] == "g3"].set_index("gsis_id")
    assert g3.loc["rb1", "k"] == 1 and g3.loc["rb1", "car"] == pytest.approx(0.75 * 15 / 20)
    # the copied pass reads every snapped row's shares as nfl_td's frame does
    frame = td.build_base(_games(), _lines())
    m = frame.merge(shares, on=["game_id", "gsis_id"], suffixes=("", "_pass"))
    assert len(m) == len(frame)
    assert np.allclose(m["ew_carry_share"], m["ew_carry_share_pass"], atol=1e-12)
    assert np.allclose(m["ew_target_share"], m["ew_target_share_pass"], atol=1e-12)


def test_a_game_never_reaches_its_own_features():
    a, sa = vt.vacated(_games(), _lines(rb2_game2_carries=12), OUTS)
    b, sb = vt.vacated(_games(), _lines(rb2_game2_carries=30), OUTS)
    pd.testing.assert_frame_equal(a[a["game_id"] == "g2"], b[b["game_id"] == "g2"])
    pd.testing.assert_frame_equal(sa[sa["game_id"] == "g2"], sb[sb["game_id"] == "g2"])


def test_the_columns_leave_a_listed_player_out_of_his_own_sums():
    listed, _ = vt.vacated(_games(), _lines(), OUTS)
    f = vt.add_vacated(td.build_base(_games(), _lines()), listed, "td")
    row = f[f["game_id"] == "g2"].set_index("gsis_id")
    rb1 = listed[(listed["game_id"] == "g2") & (listed["gsis_id"] == "rb1")].iloc[0]
    wr1 = listed[(listed["game_id"] == "g2") & (listed["gsis_id"] == "wr1")].iloc[0]
    # rb2: both listed players; at his position only rb1
    assert row.loc["rb2", "vac_car"] == pytest.approx(rb1["car"] + wr1["car"])
    assert row.loc["rb2", "vac_car_pos"] == pytest.approx(rb1["car"])
    assert row.loc["rb2", "vac_tgt_pos"] == pytest.approx(rb1["tgt"])
    # wr1 is listed (Doubtful, say) and played: only rb1 is in his sums
    assert row.loc["wr1", "vac_tgt"] == pytest.approx(rb1["tgt"])
    assert row.loc["wr1", "vac_car_pos"] == 0 and row.loc["wr1", "vac_tgt_pos"] == 0
    adj = min(1.0, row.loc["rb2", "ew_carry_share"] / max(1 - row.loc["rb2", "vac_car"], vt.MIN_DENOM))
    adj_t = min(1.0, row.loc["rb2", "ew_target_share"] / max(1 - row.loc["rb2", "vac_tgt"], vt.MIN_DENOM))
    want = row.loc["rb2", "implied"] / 7 * (0.34 * adj + 0.66 * adj_t)
    assert row.loc["rb2", "xtd_vac"] == pytest.approx(want)
    y = vt.add_vacated(td.build_base(_games(), _lines()), listed, "yards").set_index(["game_id", "gsis_id"])
    assert y.loc[("g2", "rb2"), "x_rush_vac"] == pytest.approx(row.loc["rb2", "implied"] * adj)


def test_the_rule_needs_the_bound_and_every_part():
    parts = {k: {"rows": 10, "diff": -0.1} for k in vt.PARTS}
    good = {"diff": -0.01, "se_game": 0.002}
    assert vt.rule(good, parts)["pass"]
    assert not vt.rule({"diff": -0.01, "se_game": 0.005}, parts)["pass"]          # bound above 0
    assert not vt.rule(good, dict(parts, **{"2026": {"rows": 10, "diff": 0.001}}))["pass"]
    assert not vt.rule(good, dict(parts, **{"2026": {"rows": 0, "diff": float("nan")}}))["pass"]


def test_main_never_overwrites_a_result(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    out.write_text("{}")
    monkeypatch.setattr(vt, "OUT", out)
    monkeypatch.setattr(vt, "run", lambda *a: pytest.fail("ran over a result"))
    assert vt.main([]) == 1 and out.read_text() == "{}"
