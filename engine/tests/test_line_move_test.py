"""D1-01's forward test (experiments/line_move_test.py), on made-up prices:
the snapshots it pairs, the model chance it reads, and its refusals."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from experiments import line_move_test as lm  # noqa: E402


def rows(eid, home, away, commence, seen, books):
    """books: {title: (home price, away price)}"""
    out = []
    for book, (h, a) in books.items():
        for side, price in (("home", h), ("away", a)):
            out.append({"seen_at": seen, "event_id": eid, "commence_time": commence, "home": home,
                        "away": away, "book": book, "market": "h2h", "side": side, "point": None,
                        "price": price})
    return out


def ledger():
    r = []
    # Bout 1: Monday and fight day, two US books in both, Pinnacle too.
    r += rows("e1", "Alpha One", "Beta Two", "2027-01-10T03:00:00Z", "2027-01-04T06:05:00Z",
              {"DraftKings": (-150, 130), "FanDuel": (-145, 125), "Pinnacle": (-140, 130)})
    r += rows("e1", "Alpha One", "Beta Two", "2027-01-10T03:00:00Z", "2027-01-09T22:00:00Z",
              {"DraftKings": (-170, 145), "FanDuel": (-165, 140), "BetMGM": (-200, 170),
               "Pinnacle": (-160, 150)})
    # Bout 2: no fight-day snapshot.
    r += rows("e2", "Gamma Three", "Delta Four", "2027-01-10T02:00:00Z", "2027-01-04T06:05:00Z",
              {"DraftKings": (-110, -110)})
    # Bout 3: fight day only from a book Monday lacked.
    r += rows("e3", "Eps Five", "Zeta Six", "2027-01-10T01:00:00Z", "2027-01-04T06:05:00Z",
              {"DraftKings": (120, -140)})
    r += rows("e3", "Eps Five", "Zeta Six", "2027-01-10T01:00:00Z", "2027-01-09T22:00:00Z",
              {"FanDuel": (110, -130)})
    return pd.DataFrame(r)


PICKS = [
    {"event_date": "2027-01-09", "red_corner": "Beta Two", "blue_corner": "Alpha One",
     "predicted_winner": "Alpha One", "win_prob_model": 0.7, "timestamp": "2027-01-08T10:00:00"},
    {"event_date": "2027-01-09", "red_corner": "Beta Two", "blue_corner": "Alpha One",
     "predicted_winner": "Beta Two", "win_prob_model": 0.55, "timestamp": "2027-01-09T23:00:00"},
]


def test_a_bout_needs_both_snapshots_and_a_common_us_book():
    snaps = lm.snapshots(ledger())
    assert [s["event_id"] for s in snaps] == ["e1"]
    (s,) = snaps
    assert s["books"] == 2, "BetMGM (fight day only) and Pinnacle (sharp) are not in the common set"
    import market_blend
    want = np.mean([market_blend.devig(-150, 130), market_blend.devig(-145, 125)])
    assert s["q_early"] == pytest.approx(want)
    assert s["pin_early"] == pytest.approx(market_blend.devig(-140, 130))


def test_the_model_is_the_first_pick_logged_before_fight_day_turned_to_the_home_side():
    (s,) = lm.snapshots(ledger())
    picks = sorted(PICKS, key=lambda p: p["timestamp"])
    assert lm.model_home(s, picks) == pytest.approx(0.7)
    late_only = [PICKS[1]]
    assert lm.model_home(s, late_only) is None, "a pick logged after the fight-day price is not read"
    t = lm.judged(ledger(), picks)
    assert len(t) == 1
    row = t.iloc[0]
    assert row["d"] == pytest.approx(lm._logit(0.7) - lm._logit(row["q_early"]))
    assert row["move"] > 0, "the line shortened on the home favourite"


def test_the_clustered_slope_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    groups = np.repeat(np.arange(60), 10)
    y = 0.3 * x + rng.normal(scale=0.5, size=600)
    slope, se, G = lm.clustered_slope(x, y, groups)
    assert G == 60 and abs(slope - 0.3) < 4 * se and 0 < se < 0.05


def test_it_refuses_before_its_horizon_and_after_its_run(tmp_path, monkeypatch):
    monkeypatch.setattr(lm, "PLAN_FILE", tmp_path / "plan.sha256")
    monkeypatch.setattr(lm, "OUT", tmp_path / "out.json")
    lm.check_plan(path=lm.PLAN_FILE, register=True)
    monkeypatch.setattr(lm, "count", lambda since, **k: 5)
    with pytest.raises(SystemExit, match="horizon"):
        lm.main([])
    lm.OUT.write_text("{}")
    with pytest.raises(SystemExit, match="runs once"):
        lm.main([])


def test_the_registered_plan_states_what_it_can_detect():
    assert "Smallest detectable effect" in lm.plan_text()
    reg = Path(lm.__file__).with_name("line_move_test_plan.sha256")
    if reg.exists():
        assert json.loads(reg.read_text())["sha256"] == lm.plan_sha256()
