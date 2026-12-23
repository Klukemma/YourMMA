"""experiments/median_map_test.py (B1-11): the plan is the registered one,
and the map and the shown rows are as the plan writes them, on hand-made
numbers (no real outcome is read here)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import median_map_test as mm  # noqa: E402
import props_design as pdz  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not mm.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(mm.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(mm.__doc__)


def test_the_plan_states_its_rule_and_power():
    plan = pdz.plan_text(mm.__doc__)
    for words in ("strictly closer", "+0.05 yards", "at least 300 rows", "Smallest detectable effect",
                  "Nothing below was tuned", "The future guard"):
        assert words in plan
    assert "@@" not in plan


def test_the_map_keeps_the_order_and_moves_big_projections_to_their_median():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 120, 20000)
    y = np.where(p > 60, p - 10, p) + rng.normal(0, 5, p.size)     # the top runs 10 high
    m = mm.MedianMap().fit(p, y)
    grid = np.linspace(-5, 200, 500)
    out = m.predict(grid)
    assert np.all(np.diff(out) >= -1e-12) and out.min() >= 0
    assert m.predict(np.array([100.0]))[0] == pytest.approx(90, abs=1.5)
    assert m.predict(np.array([30.0]))[0] == pytest.approx(30, abs=1.5)
    # beyond the last point: slope 1, moved by that point's gap
    assert m.predict(np.array([190.0]))[0] - m.predict(np.array([180.0]))[0] == pytest.approx(10.0)
    assert np.isnan(m.predict(np.array([np.nan]))[0])


def test_shown_rows_are_each_team_games_top_three():
    pf = pd.DataFrame({"game_id": ["g"] * 5 + ["h"] * 2, "team": ["A"] * 4 + ["B"] + ["A"] * 2,
                       "gsis_id": list("abcdeab")})
    pb = pd.Series([10.0, 50.0, 30.0, 30.0, 5.0, 1.0, 2.0])
    sel = np.ones(7, bool)
    got = mm.shown(pf, "rec", sel, pb)
    assert got.tolist() == [False, True, True, True, True, True, True]
    assert mm.shown(pf, "pass", sel, pb).all()
    assert mm.leaders(pf, sel, pb).tolist() == [False, True, False, False, True, False, True]
