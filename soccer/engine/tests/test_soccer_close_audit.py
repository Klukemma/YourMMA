"""G1-05's closing-price ledger and G1-09's data-quality audit (soccer)."""
import copy
import math

import pandas as pd
import pytest

import soccer_close as sc
import soccer_miss_audit as ma


def _matches():
    return pd.DataFrame({"match_id": ["m1", "m2"], "league": ["E0", "E0"], "season": [2026, 2026],
                         "home": ["Ars", "Che"], "away": ["Liv", "Tot"], "date": ["2026-12-20", "2026-12-20"],
                         "result": ["A", "H"], "avgc_h": [2.0, None], "avgc_d": [3.5, None], "avgc_a": [4.0, None]})


def _pick(mid, home, away, result, pick, p, **kw):
    return dict({"match_id": mid, "league": "E0", "season": 2026, "home": home, "away": away,
                 "kickoff": "2026-12-20T15:00:00Z", "final": {"home": 0, "away": 1, "result": result},
                 "pick": pick, "correct": pick == result, "p_h": p[0], "p_d": p[1], "p_a": p[2],
                 "pick_prob": max(p), "market": {"p_h": 0.5, "p_d": 0.3, "p_a": 0.2},
                 "prices_at": "2026-12-19T15:00:00Z"}, **kw)


def _log():
    return {"picks": {
        "m1": _pick("m1", "Ars", "Liv", "A", "H", (0.7, 0.2, 0.1),
                    kickoff_sources={"ESPN": "2026-12-20T15:00:00Z", "fixturedownload.com": "2026-12-20T17:30:00Z"}),
        "m2": _pick("m2", "Che", "Tot", "H", "H", (0.6, 0.25, 0.15), market=None),
        "m3": _pick("m3", "Bur", "Lee", "D", "H", (0.5, 0.3, 0.2),
                    final={"home": 1, "away": 1, "result": "D", "provisional": True, "source": "ESPN"},
                    corrections=[{"by": "football-data.co.uk", "was": {"result": "H"}}]),
    }}


def test_the_close_is_written_once_from_football_data_and_a_gap_says_why():
    log = _log()
    assert sc.attach(log, _matches()) == 1
    m1, m2, m3 = (log["picks"][k] for k in ("m1", "m2", "m3"))
    inv = [1 / 2.0, 1 / 3.5, 1 / 4.0]
    assert m1["close_prob"] == pytest.approx({"H": inv[0] / sum(inv), "D": inv[1] / sum(inv), "A": inv[2] / sum(inv)})
    assert m1["price_age_h"] == 24 and m1["close_source"] == sc.CLOSE_SOURCE
    assert m2["close_reason"] == sc.NO_CLOSE and m2["price_age_reason"] == sc.NO_PRICE
    assert "close_prob" not in m3 and "close_reason" not in m3          # not posted yet: looked at again later
    before = copy.deepcopy(log)
    assert sc.attach(log, _matches()) == 0 and log == before
    rec = sc.record(log)["all"]
    assert (rec["settled"], rec["with_close"], rec["priced"], rec["priced_with_close"]) == (3, 1, 2, 1)
    assert rec["missing"] == {sc.NO_CLOSE: 1, "football-data.co.uk has not posted the match yet": 1}


def test_the_audit_checks_every_settled_pick_and_voids_nothing(tmp_path):
    log = _log()
    before = copy.deepcopy(log)
    out = ma.audit(log, path=tmp_path / "miss_audit.json")
    assert log == before
    assert out["graded"] == 3 and out["misses"] == 2
    c = out["checks"]
    assert (c["result_corrected"]["flagged"], c["result_provisional"]["flagged"],
            c["kickoff_sources_disagree"]["flagged"]) == (1, 1, 1)
    assert [w["id"] for w in out["worst"]] == ["m1", "m3"]
    assert out["worst"][0]["loss"] == pytest.approx(-math.log(0.1))
    assert out["worst"][0]["flags"][0]["source"].endswith("picks[m1].kickoff_sources")
    first = (tmp_path / "miss_audit.json").read_bytes()
    ma.audit(copy.deepcopy(before), path=tmp_path / "miss_audit.json")
    assert (tmp_path / "miss_audit.json").read_bytes() == first


def test_g1_20_the_season_range_reads_each_leagues_current_season_priced_or_not():
    import soccer_predict as sp
    picks = [{"league": "E0", "season": 2025, "final": {"result": "H"}, "correct": True, "pick_prob": 0.9}] + \
            [{"league": "E0", "season": 2026, "final": {"result": "H"}, "correct": k < 5, "pick_prob": 0.5,
              "market": None} for k in range(10)] + \
            [{"league": "USA", "season": 2026, "final": {"result": "A"}, "correct": True, "pick_prob": 0.6},
             {"league": "USA", "season": 2026, "void": "no result", "pick_prob": 0.6}]
    pooled = sp.season_range(picks)
    assert (pooled["right"], pooled["settled"], pooled["scope"]) == (6, 11, "in each league's current season")
    e0 = sp.season_range([p for p in picks if p["league"] == "E0"], one_league=True)
    assert (e0["right"], e0["settled"], e0["scope"]) == (5, 10, "in its 2026-27 season")
    assert sp.season_range([p for p in picks if p["league"] == "USA"], True)["scope"] == "in its 2026 season"
