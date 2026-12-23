"""E1-04's registered test code, on made-up rows (the real run waits for
1,000 settled matches): which ESPN price a match is judged on, the rule, and
that the dry run reads no result."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import espn_price_test as ept  # noqa: E402


def _espn(rows):
    t = pd.DataFrame(rows)
    t["seen_at"] = pd.to_datetime(t["seen_at"], utc=True)
    t["key"] = [("E2", "A", "B", "2027-01-09")] * len(t)
    return t


def _pick(result="H", kickoff="2027-01-09T15:00:00Z", **kw):
    p = {"match_id": "E2-20270109-a-b", "league": "E2", "home": "A", "away": "B", "kickoff": kickoff,
         "basis": "model", "model": {"p_h": 0.5, "p_d": 0.3, "p_a": 0.2},
         "final": {"result": result} if result else None}
    p.update(kw)
    return {"picks": {p["match_id"]: p}}


def test_the_price_is_the_last_seen_twelve_hours_before_the_posting_draftkings_first():
    espn = _espn([
        {"seen_at": "2027-01-05T10:00:00Z", "book": "Bet 365", "home_dec": 2.0, "draw_dec": 3.5, "away_dec": 4.0},
        {"seen_at": "2027-01-06T10:00:00Z", "book": "Bet 365", "home_dec": 2.1, "draw_dec": 3.4, "away_dec": 3.9},
        {"seen_at": "2027-01-06T10:00:00Z", "book": "DraftKings", "home_dec": 2.2, "draw_dec": 3.3, "away_dec": 3.6},
        {"seen_at": "2027-01-08T10:00:00Z", "book": "DraftKings", "home_dec": 1.5, "draw_dec": 4.0, "away_dec": 7.0}])
    fd = pd.DataFrame({"key": [("E2", "A", "B", "2027-01-09")] * 2, "avg_h": [None, 2.0], "avg_d": [None, 3.4],
                       "avg_a": [None, 3.8],
                       "seen_at": pd.to_datetime(["2027-01-06T12:00:00Z", "2027-01-07T15:00:00Z"], utc=True)})
    post = ept.posting(fd, ("E2", "A", "B", "2027-01-09"), pd.Timestamp("2027-01-09T15:00:00Z"))
    assert post == pd.Timestamp("2027-01-07T15:00:00Z")                 # the first row with all three averages
    e = ept.espn_at(espn, ("E2", "A", "B", "2027-01-09"), post - ept.LEAD)
    assert e["book"] == "DraftKings" and np.allclose(e["p"], ept.no_vig([2.2, 3.3, 3.6]))
    rs = ept.rows(_pick(), espn, fd)
    assert len(rs) == 1 and rs[0]["y"] == 0 and rs[0]["group"] == "europe"
    # A match football-data.co.uk never priced is posted at its kickoff.
    assert ept.posting(fd.iloc[:0], ("E2", "A", "B", "2027-01-09"), pd.Timestamp("2027-01-09T15:00:00Z")) \
        == pd.Timestamp("2027-01-09T15:00:00Z")


def test_void_provisional_early_and_unpriced_picks_are_not_rows():
    espn = _espn([{"seen_at": "2027-01-05T10:00:00Z", "book": "DraftKings", "home_dec": 2.0, "draw_dec": 3.5,
                   "away_dec": 4.0}])
    fd = pd.DataFrame(columns=["key", "seen_at", "avg_h", "avg_d", "avg_a"])
    assert ept.rows(_pick(void="rescheduled"), espn, fd) == []
    assert ept.rows(_pick(final={"result": "H", "provisional": True}), espn, fd) == []
    assert ept.rows(_pick(kickoff="2026-12-26T15:00:00Z"), espn, fd) == []        # before the archive's window
    assert ept.rows(_pick(result=None), espn, fd) == []
    assert len(ept.rows(_pick(result=None), espn, fd, settled=False)) == 1        # the dry run: no result needed


def _synthetic(n, espn_sharper, seed=0):
    rng = np.random.default_rng(seed)
    rs = []
    for i in range(n):
        true = rng.dirichlet([4, 2.5, 3])
        e = 0.9 * true + 0.1 * np.array([0.45, 0.27, 0.28]) if espn_sharper else np.array([0.45, 0.27, 0.28])
        m = 0.6 * true + 0.4 * np.array([0.45, 0.27, 0.28]) if espn_sharper else true
        rs.append({"match_id": str(i), "league": "E0" if i % 2 else "ARG", "group": "top" if i % 2 else "extra",
                   "week": f"w{i % 60}", "espn": e, "model": m, "book": "DraftKings",
                   "fd": e if i % 3 == 0 else None, "y": int(rng.choice(3, p=true))})
    return rs


def test_a_sharper_calibrated_price_passes_and_a_blunt_one_fails():
    good = ept.judge(_synthetic(6000, True))
    assert good["rule_a_interval_below_zero"] and good["pooled"]["hi"] < 0
    assert set(good["by_group"]) == {"top", "extra"} and good["gap_to_football_data"]["n"] > 0
    bad = ept.judge(_synthetic(6000, False))
    assert bad["verdict"] == "FAIL" and not bad["rule_a_interval_below_zero"]


def test_calibration_is_per_outcome_and_tercile():
    p = np.random.default_rng(2).dirichlet([4, 2.5, 3], size=300)
    y = np.array([0] * 150 + [1] * 90 + [2] * 60)
    cal = ept.calibration(p, y)
    assert set(cal) == {"h", "d", "a"} and all(len(v) == 3 for v in cal.values())
    assert sum(t["n"] for t in cal["h"]) == 300


def test_the_three_way_predicted_se_is_zero_when_nothing_moves_and_reads_no_outcome():
    p = np.tile([0.5, 0.3, 0.2], (50, 1))
    assert ept.predicted_se3(p, p, p, ["a"] * 50) == 0
    import inspect
    assert "y" not in inspect.signature(ept.predicted_se3).parameters


def test_the_run_refuses_before_a_thousand_rows_and_the_plan_says_what_it_can_detect(monkeypatch, tmp_path):
    assert "Smallest detectable effect" in ept.plan_text()
    monkeypatch.setattr(ept, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(ept.sl, "load", lambda: {"picks": {}})
    monkeypatch.setattr(ept, "archive", lambda kind: pd.DataFrame(columns=["key", "seen_at"]))
    if ept.PLAN_FILE.exists():
        with pytest.raises(SystemExit, match="not yet"):
            ept.main([])
