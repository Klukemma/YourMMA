"""G1-05's closing-price ledger and G1-09's data-quality audit (NFL)."""
import copy
import json

import pandas as pd
import pytest

import nfl_close
import nfl_miss_audit as ma
import nfl_odds as no


def _games():
    return pd.DataFrame({
        "game_id": ["a", "b", "c"], "played": [True, True, True],
        "home_ml": [-150, 120, None], "away_ml": [130, -140, None],
        "home_qb_id": ["00-1", "00-2", "00-3"], "home_qb": ["Home One", "Home Two", "Home Three"],
        "away_qb_id": ["00-4", "00-5", "00-6"], "away_qb": ["Away Four", "Away Five", "Away Six"]})


def _log():
    def pick(gid, correct, prob, market, home_qb, as_of="2026-12-20T12:00:00Z", first=None):
        return {"game_id": gid, "season": 2026, "week": 16, "game_type": "REG", "home": "H", "away": "A",
                "kickoff": "2026-12-20T18:00:00Z", "final": {"home": 20, "away": 10}, "correct": correct,
                "pick": "H", "pick_prob": prob, "market_prob": market, "market": {"as_of": as_of},
                "home_qb": {"id": home_qb, "name": "Logged"}, "away_qb": {"id": None}, "first": first or {}}
    return {"picks": {
        "a": pick("a", False, 0.8, no._no_vig(-150, 130) + 0.15, "00-9",
                  first={"price_as_of": "2026-12-17T18:00:00Z", "market_prob": 0.5}),
        "b": pick("b", True, 0.6, 0.45, "00-2", as_of=None),
        "c": pick("c", True, 0.55, 0.5, "00-3"),
        "d": dict(pick("d", None, 0.5, 0.5, "00-1"), final=None),           # not played yet
    }}


def test_the_close_is_written_once_beside_each_graded_pick_and_a_gap_says_why():
    log, games = _log(), _games()
    assert nfl_close.attach(log, games) == 2
    a, b, c, d = (log["picks"][k] for k in "abcd")
    assert a["close_prob"] == pytest.approx(no._no_vig(-150, 130)) and a["close_source"] == nfl_close.CLOSE_SOURCE
    assert a["price_age_h"] == 6 and a["first_age_h"] == 72
    assert b["price_age_h"] is None and b["price_age_reason"] == nfl_close.NO_PRICE_TIME
    assert b["first_age_reason"] == nfl_close.NO_FIRST
    assert c["close_reason"] == nfl_close.NO_CLOSE and "close_prob" not in c
    assert "close_prob" not in d and "close_reason" not in d
    before = copy.deepcopy(log)
    assert nfl_close.attach(log, games) == 0 and log == before         # kept, never rewritten
    rec = nfl_close.record(log)["by_season"][0]
    assert rec["regular"] == {"graded": 3, "with_close": 2, "share": pytest.approx(2 / 3)}
    assert rec["missing"] == {nfl_close.NO_CLOSE: 1}


def test_the_audit_checks_every_graded_pick_cites_its_rows_and_voids_nothing(tmp_path):
    log, games = _log(), _games()
    before = copy.deepcopy(log)
    out = ma.audit(log, games, path=tmp_path / "miss_audit.json")
    assert log == before                                              # a flag never voids a pick
    assert out["graded"] == 3 and out["misses"] == 1
    qb, price = out["checks"]["qb_not_started"], out["checks"]["price_far_from_close"]
    assert (qb["checked"], qb["flagged"], qb["misses"]["flagged"]) == (3, 1, 1)
    assert (price["checked"], price["flagged"], price["not_checked"]) == (2, 1, 1)
    worst = out["worst"][0]
    assert worst["id"] == "a" and worst["loss"] == pytest.approx(-__import__("math").log(0.2))
    flags = {f["check"]: f for f in worst["flags"]}
    assert flags["qb_not_started"]["started"] == "Home One" and "game_id=a home_qb_id" in flags["qb_not_started"]["source"]
    assert flags["price_far_from_close"]["gap"] == pytest.approx(0.15)
    first = (tmp_path / "miss_audit.json").read_bytes()
    ma.audit(copy.deepcopy(before), games, path=tmp_path / "miss_audit.json")
    assert (tmp_path / "miss_audit.json").read_bytes() == first       # the same inputs, the same flags
    assert "generated" not in json.loads(first)


def test_g1_20_the_season_range_counts_the_latest_season_and_each_ticket_kind_has_one():
    import nfl_export as nx
    import nfl_sgp2 as sgp2
    graded = [{"season": 2025, "pick_prob": 0.9, "correct": False}] + \
             [{"season": 2026, "pick_prob": 0.7, "correct": k < 9} for k in range(12)]
    er = nx.season_range(graded)
    assert (er["right"], er["settled"], er["scope"]) == (9, 12, "in the 2026 season")
    assert er["lo"] <= 9 <= er["hi"] and er["word"] == "inside"
    assert nx.season_range([])["reason"] == "nothing settled yet"

    def ticket(kind, result, chance):
        return {"version": sgp2.VERSION, "kind": kind, "built": True, "result": result, "chance_graded": chance,
                "chance": chance, "legs": []}
    log = {"picks": {f"g{k}": {"season": 2026, "kickoff": f"2026-12-{10 + k}T18:00:00Z", "tickets_graded": True,
                               "tickets": [ticket("small", "won" if k % 2 else "lost", 0.5),
                                           ticket("large", "lost", 0.05)]} for k in range(6)}}
    kinds = nx._live(log, sgp2)[1]["kinds"]
    assert (kinds["small"]["expected_range"]["right"], kinds["small"]["expected_range"]["settled"]) == (3, 6)
    assert kinds["large"]["expected_range"]["right"] == 0 and kinds["rookie"]["expected_range"]["settled"] == 0
