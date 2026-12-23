"""experiments/last_game_test.py (B1-09): the plan is the registered one,
and the features are as the plan writes them, on hand-made rows (no real
outcome is read here)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import last_game_test as lg  # noqa: E402
import props_design as pdz  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not lg.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(lg.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(lg.__doc__)


def test_the_plan_states_its_family_rule_and_power():
    plan = pdz.plan_text(lg.__doc__)
    for words in ("z = 2.3940", "family of three", "2014-2019, 2020-2025 and 2026 alone",
                  "Smallest detectable effect", "Nothing below was tuned", "under half"):
        assert words in plan
    assert "@@" not in plan


def _games():
    return pd.DataFrame({"game_id": ["g1", "g2", "g3"], "played": [True, True, False]})


def _lines():
    return pd.DataFrame({
        "game_id": ["g1", "g1", "g1", "g2", "g2", "g3", "g3"],
        "gsis_id": ["a", "b", "c", "a", "b", "a", "b"],
        "team": ["T"] * 7,
        "carries": [10.0, 10.0, 0.0, 2.0, 18.0, 0.0, 0.0],
        "targets": [2.0, 0.0, 8.0, 1.0, 3.0, 0.0, 0.0],
        "in_snaps": [True, True, True, True, False, True, True],
        "offense_pct": [0.6, 0.5, 0.9, 0.2, np.nan, 0.0, 0.0]})


def _td_frame():
    return pd.DataFrame({"game_id": ["g1", "g2", "g2"], "gsis_id": ["a", "a", "b"],
                         "ew_snap_pct": [0.0, 0.6, 0.5]})


def test_the_last_game_is_read_from_the_line_before_and_partial_needs_a_snap_count():
    t = lg.last_games(_games(), _lines(), _td_frame())
    # a's last game before g3 is g2: 0.2 of the snaps against 0.6 carried in -> partial
    assert t[("g3", "a")][0] == pytest.approx(0.2)
    assert t[("g3", "a")][1] == pytest.approx(2 / 20) and t[("g3", "a")][2] == pytest.approx(1 / 4)
    assert t[("g3", "a")][3] == pytest.approx(0.6)
    # b's g2 line has no snap count
    assert np.isnan(t[("g3", "b")][0])
    assert ("g1", "a") not in t          # no earlier game
    f = lg.add_last(pd.DataFrame({"game_id": ["g3", "g3", "g1"], "gsis_id": ["a", "b", "a"],
                                  "ew_snap_pct": [0.5, 0.45, 0.0], "ew_carry_share": [0.3, 0.6, 0.0],
                                  "ew_target_share": [0.2, 0.1, 0.0]}), t).set_index("gsis_id", append=True)
    rows = f.reset_index(level=0, drop=True)
    a3, b3 = rows.iloc[0], rows.iloc[1]
    assert a3["partial_last"] == 1 and a3["l1_snap"] == pytest.approx(0.2)
    assert a3["l1_d_car"] == pytest.approx(0.1 - 0.3) and a3["l1_d_tgt"] == pytest.approx(0.25 - 0.2)
    assert b3["partial_last"] == 0 and b3["l1_snap"] == pytest.approx(0.45)   # no count: his own average
    assert b3["l1_d_car"] == pytest.approx(18 / 20 - 0.6)
    a1 = rows.iloc[2]
    assert a1["l1_d_car"] == 0 and a1["l1_d_tgt"] == 0 and a1["partial_last"] == 0
