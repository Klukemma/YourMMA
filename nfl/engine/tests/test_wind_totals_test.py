"""experiments/wind_totals_test.py: wind and totals, pre-registered. These
check the plan is the registered one and the rows, choice and rule are as
written, on a hand-made schedule (no real win rate is computed here)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import wind_totals_test as wt  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    assert json.loads(wt.PLAN_FILE.read_text())["sha256"] == wt.plan_sha256()


def test_the_plan_says_it_is_an_upper_bound_and_what_was_seen():
    plan = wt.plan_text()
    for words in ("UPPER BOUND, NOT A LIVE RULE", "-0.078", "-0.084", "0.5238", "z = 1.645",
                  "at least 100 DEV bets", "A pass therefore ships nothing"):
        assert words in plan


def _games(rows):
    return pd.DataFrame(rows, columns=["season", "gameday", "home_score", "away_score", "total_line",
                                       "roof", "wind", "temp", "under_odds"])


def test_rows_keep_outdoor_played_games_and_drop_pushes():
    g = wt.rows(_games([
        (2010, "2010-10-01", 20, 20, 41.5, "outdoors", 15, 40, -110),   # under
        (2010, "2010-10-01", 21, 20, 41.0, "outdoors", 15, 40, -110),   # push: no bet
        (2010, "2010-10-01", 30, 20, 41.5, "dome", None, None, -110),   # dome
        (2010, "2010-10-01", None, None, 41.5, "open", 15, 40, -110),   # not played
        (2026, "2026-12-21", 10, 10, 41.5, "outdoors", 15, 40, -110),   # after the cut
    ]))
    assert len(g) == 1 and g["under"].tolist() == [1]


def test_wilson_and_the_choice_on_dev():
    assert wt.wilson_lower(60, 100) == pytest.approx(0.5185, abs=1e-3)
    assert wt.wilson_lower(0, 0) is None
    dev = [(2008, "2008-10-01", 10, 10, 41.5, "outdoors", w, 50, -110) for w in [10] * 120 + [20] * 110]
    best, table = wt.choose(wt.rows(_games(dev)))
    assert table[10]["bets"] == 230 and table[20]["bets"] == 110
    assert best == 10            # every bet won at both: the tie goes to the lower W


def test_main_never_overwrites_a_result(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    out.write_text("{}")
    monkeypatch.setattr(wt, "OUT", out)
    monkeypatch.setattr(wt, "run", lambda *a: pytest.fail("ran over a result"))
    assert wt.main([]) == 1 and out.read_text() == "{}"
