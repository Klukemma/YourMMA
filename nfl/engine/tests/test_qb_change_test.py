"""experiments/qb_change_test.py (B1-15): the plan is the registered one,
and the features are as the plan writes them, on hand-made rows (no real
outcome is read here)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import props_design as pdz  # noqa: E402
import qb_change_test as qc  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not qc.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(qc.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(qc.__doc__)


def test_the_plan_states_its_family_rule_and_power():
    plan = pdz.plan_text(qc.__doc__)
    for words in ("z = 2.3940", "family of three", "2014-2019, 2020-2025 and 2026 alone",
                  "Smallest detectable effect", "never the\n  passer with the most snaps"):
        assert words in plan
    assert "@@" not in plan


def test_a_new_starter_moves_his_receivers_by_the_rating_gap_and_never_the_quarterback():
    games = pd.DataFrame({"game_id": ["g1", "g2", "g3"], "season": [2020, 2020, 2020],
                          "played": [True, True, False]})
    td = pd.DataFrame({"game_id": ["g1", "g1", "g2", "g2", "g3", "g3", "g3"],
                       "gsis_id": ["wr", "qb1", "wr", "qb1", "wr", "qb2", "rb"],
                       "team": ["A"] * 7, "position": ["WR", "QB", "WR", "QB", "WR", "QB", "RB"],
                       "ew_carry_share": [0.0, 0.05, 0.0, 0.06, 0.0, 0.2, 0.5]})
    st = {("g1", "A"): ("qb1", 1.0, 0), ("g2", "A"): ("qb1", 3.0, 0), ("g3", "A"): ("qb2", -2.0, 1)}
    table = qc.qb_table(games, td, st)
    assert table[("g1", "wr")][2] == 0.0                       # no earlier game
    assert table[("g2", "wr")][2] == pytest.approx(3.0 - 1.0)
    ew = 1.0 + (0.25 / (0.75 * 0.25 + 0.25)) * (3.0 - 1.0)
    assert table[("g3", "wr")][2] == pytest.approx(-2.0 - ew)
    f = qc.add_qbc(td, table).set_index(["game_id", "gsis_id"])
    assert f.loc[("g3", "wr"), "qbc_wr"] == 1 and f.loc[("g3", "wr"), "qb_run_wr"] == pytest.approx(0.2)
    assert f.loc[("g3", "rb"), "qbc_rb"] == 1 and f.loc[("g3", "rb"), "qbc_wr"] == 0
    assert (f.loc[("g3", "qb2"), qc.QBC] == 0).all()
