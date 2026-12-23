"""nfl_first_td.py and experiments/first_td_test.py: which side scored each
game's first touchdown (read from play-by-play and checked against the
running score), the model the registered test fitted, and what the app is
given. Hand-made plays and rows; no real outcome is scored here except in
the one snapshot-marked check that the live model is the test's own."""

import gzip
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE / "experiments"))
sys.path.insert(0, str(ENGINE.parents[1] / "scripts"))

import nfl_first_td as ft  # noqa: E402
import first_td_test as tt  # noqa: E402


# ---------------------------------------------------------------- the plays

def _play(gid, pid, qtr, h, a, td=None, final=(None, None), home="KC", away="LV", season=2025, order=None):
    return {"game_id": gid, "season": season, "week": 1, "home_team": home, "away_team": away,
            "play_id": pid, "order_sequence": order if order is not None else pid, "qtr": qtr,
            "touchdown": 1 if td else 0, "td_team": td, "total_home_score": h, "total_away_score": a,
            "home_score": final[0], "away_score": final[1]}


def _plays():
    rows = []
    # g1: a home field goal, then an away touchdown in the 2nd; ends 10-14.
    f1 = (10, 14)
    rows += [_play("g1", 1, 1, 0, 0, final=f1), _play("g1", 40, 1, 3, 0, final=f1),
             _play("g1", 90, 2, 3, 6, td="LV", final=f1), _play("g1", 91, 2, 3, 7, final=f1),
             _play("g1", 200, 3, 10, 7, td="KC", final=f1), _play("g1", 300, 4, 10, 14, td="LV", final=f1)]
    # g2: no touchdown, 6-3.
    f2 = (6, 3)
    rows += [_play("g2", 1, 1, 3, 0, final=f2), _play("g2", 2, 3, 3, 3, final=f2), _play("g2", 3, 4, 6, 3, final=f2)]
    # g3: the touchdown flag says KC, the running score says LV jumped first.
    f3 = (7, 6)
    rows += [_play("g3", 1, 1, 0, 6, td="KC", final=f3), _play("g3", 2, 4, 7, 6, final=f3)]
    # g4: still in the 2nd quarter.
    rows += [_play("g4", 1, 2, 7, 0, td="KC", final=(7, 0))]
    # g5: listed out of order in the file; order_sequence puts the away TD first.
    f5 = (7, 7)
    rows += [_play("g5", 10, 4, 7, 7, td="KC", final=f5, order=20), _play("g5", 20, 1, 0, 7, td="LV", final=f5, order=10)]
    # g6: an old code (OAK) that is today's LV.
    f6 = (0, 7)
    rows += [_play("g6", 1, 5, 0, 7, td="OAK", final=f6, away="OAK")]
    return pd.DataFrame(rows)


def test_the_first_touchdown_is_the_first_scoring_play_and_must_match_the_running_score():
    rows, dropped = ft.extract(_plays())
    got = rows.set_index("game_id")
    assert got.loc["g1", "first_td_side"] == "away" and got.loc["g1", "first_td_team"] == "LV"
    assert got.loc["g1", "first_td_qtr"] == 2
    assert got.loc["g2", "first_td_side"] == "" and got.loc["g2", "first_td_team"] == ""
    assert pd.isna(got.loc["g2", "first_td_qtr"])
    assert got.loc["g5", "first_td_side"] == "away"           # play order, not file order
    assert got.loc["g6", "first_td_team"] == "LV" and got.loc["g6", "first_td_qtr"] == 5
    assert set(dropped) == {"g3", "g4"}
    assert "six-point" in dropped["g3"] and "not over" in dropped["g4"]


def _body(frame):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(frame.to_csv(index=False).encode())
    return buf.getvalue()


def test_sync_writes_the_season_keeps_it_when_the_download_fails_or_loses_a_game(tmp_path):
    path = tmp_path / "first_td.csv.gz"
    plays = _plays()
    logs = []
    r = ft.sync(seasons=[2025], fetch=lambda url: _body(plays), path=path, now=2025, log=logs.append)
    assert r["changed"] == [2025] and path.exists()
    t = ft.load(path)
    assert list(t.columns) == ft.COLUMNS and len(t) == 4
    assert any("left out g3" in line for line in logs)
    # The same download again: nothing rewritten, the file's bytes unchanged.
    before = path.read_bytes()
    assert ft.sync(seasons=[2025], fetch=lambda url: _body(plays), path=path, now=2025, log=logs.append)["changed"] == []
    assert path.read_bytes() == before

    def broken(url):
        raise OSError("cut")
    r = ft.sync(seasons=[2025], fetch=broken, path=path, now=2025, log=logs.append)
    assert 2025 in r["kept"] and path.read_bytes() == before
    # A download that no longer has a game on file keeps the season as it was.
    r = ft.sync(seasons=[2025], fetch=lambda url: _body(plays[plays["game_id"] != "g1"]), path=path, now=2025,
                log=logs.append)
    assert 2025 in r["kept"] and "g1" in r["kept"][2025] and path.read_bytes() == before


def test_the_snapshot_on_file_has_one_row_a_game_and_the_columns():
    t = ft.load()
    assert list(t.columns) == ft.COLUMNS and t["game_id"].is_unique
    assert set(t["first_td_side"]) <= {"home", "away", ""}
    none = t["first_td_side"] == ""
    assert (t.loc[none, "first_td_team"] == "").all() and t.loc[none, "first_td_qtr"].isna().all()
    assert t.loc[~none, "first_td_qtr"].between(1, 6).all()


# ---------------------------------------------------------------- the model

def test_implied_points_and_the_even_race():
    h, a = ft.implied([45.0, 10.0], [7.0, 30.0])
    assert list(h) == [26.0, 20.0] and list(a) == [19.0, 1.0]      # never under one point
    race = ft.FirstTd("points", {"k": 0.1, "a0": 0.0, "a1": 1.0}, 1)
    ph, pa, pn = race.predict([45.0], [7.0])
    assert pn[0] == pytest.approx(math.exp(-4.5))
    assert ph[0] / (ph[0] + pa[0]) == pytest.approx(26 / 45)
    assert ph[0] + pa[0] + pn[0] == pytest.approx(1)
    # No touchdown is clipped to [0.0001, 0.5].
    assert ft.FirstTd("points", {"k": 5.0, "a0": 0, "a1": 1}, 1).predict([40.0], [0.0])[2][0] == ft.NONE_CLIP[0]


def test_the_fits_recover_what_made_the_data():
    rng = np.random.default_rng(7)
    n = 40000
    total = rng.uniform(35, 55, n)
    spread = rng.normal(0, 6, n)
    true = ft.FirstTd("points", {"k": 0.11, "a0": 0.1, "a1": 1.5}, n)
    ph, pa, pn = true.predict(total, spread)
    u = rng.random(n)
    side = np.where(u < ph, "home", np.where(u < ph + pa, "away", ""))
    rows = pd.DataFrame({"total_line": total, "spread_line": spread, "first_td_side": side})
    m = ft.fit(rows, "points")
    assert m.params["a0"] == pytest.approx(0.1, abs=0.03) and m.params["a1"] == pytest.approx(1.5, abs=0.1)
    assert m.params["k"] == pytest.approx(0.11, abs=0.01)
    c = ft.fit(rows, "constant")
    assert c.params["none"] == pytest.approx((side == "").mean())
    assert c.params["home_share"] == pytest.approx((side == "home").sum() / (side != "").sum())
    assert ft._none_rate_fit([40.0, 45.0], [0, 0]) == 1.0        # no game without one: the bound


def test_walk_forward_fits_each_season_on_the_seasons_before_it_only():
    rows = pd.DataFrame({"season": [2003] * 4 + [2004] * 4 + [2005] * 2,
                         "total_line": [44.0] * 10, "spread_line": [3.0] * 10,
                         "first_td_side": ["home", "home", "away", ""] + ["away"] * 4 + [np.nan, np.nan]})
    out = ft.walk_forward(rows, "constant", start=2004, end=2005)
    models = out.attrs["models"]
    assert models[2004].params["home_share"] == pytest.approx(2 / 3) and models[2004].games == 4
    assert models[2005].games == 8 and models[2005].params["home_share"] == pytest.approx(2 / 7)
    assert out.loc[rows["season"] == 2003, "p_home"].isna().all()
    assert ft.log_loss([0.5], [0.4], [0.1], [""])[0] == pytest.approx(-math.log(0.1))


# ---------------------------------------------------------------- what the app gets

def _result(ship="M"):
    return {"plan_registered_at": "2026-12-23T18:48:58Z", "judged": [2006, 2025], "rows": 100, "cut": "C",
            "verdict": {"ship": ship}, "log_loss": {"A": 0.72},
            "results": {"M": {"log_loss": 0.70, "pooled": {"lo": -0.03, "hi": -0.01}}},
            "calibration": {"M": {"likelier_overall": {"games": 100, "mean_chance": 0.6, "observed": 0.59},
                                  "likelier": [{"from": 0.0, "to": 0.55, "games": 50}], "none": {"mean_chance": 0.005}}},
            "season_2026_calibration": {"M": {"likelier_overall": {"games": 9, "observed": 0.5}}}}


def test_the_record_is_the_result_files_and_a_failed_test_ships_nothing():
    rec = ft.record(_result())
    assert rec["shipped"] == "M" and rec["log_loss"] == 0.70 and rec["log_loss_constant"] == 0.72
    assert rec["likelier"]["observed"] == 0.59 and rec["season_2026"] == {"through": "C", "games": 9, "observed": 0.5}
    failed = ft.record(_result(ship=None))
    assert failed["shipped"] is None and "failed" in failed["reason"]
    assert ft.record({})["shipped"] is None
    assert ft.live(None, None, 2026, result=_result(ship=None)) is None


def test_a_game_gets_the_chances_from_its_own_lines_or_says_why():
    lv = ft.Live("M", ft.FirstTd("points", {"k": 0.12, "a0": 0.1, "a1": 1.5}, 10), 2026)
    up = {"game_id": "g", "status": "upcoming", "home": "KC", "away": "LV", "market_total": 47.5, "market_spread": -3.0}
    ft.attach(up, lv)
    f = up["first_td"]
    assert f["likelier"] == "LV" and f["away"] > f["home"] and f["home"] + f["away"] + f["none"] == pytest.approx(1)
    assert f["fitted_on"] == "2003-2025" and f["basis"] == ft.BASIS["M"]
    bare = {"game_id": "g", "status": "upcoming", "home": "KC", "away": "LV", "market_total": None, "market_spread": None}
    assert ft.attach(bare, lv)["first_td"]["home"] is None and ft.attach(bare, lv)["first_td"]["reason"] == ft.NO_LINES["M"]
    # Under way with no pick logged: no chance, and why.
    started = dict(up, status="in progress")
    assert ft.attach(started, lv)["first_td"]["reason"] == ft.NO_PICK
    # Over: the logged one, graded on the play-by-play (or why not yet).
    logged = {"first_td": dict(f)}
    final = dict(up, status="final", market_total=60.0)
    ft.attach(final, lv, logged, {"g": "away"})
    assert final["first_td"]["home"] == f["home"]                       # logged, not recomputed
    assert final["first_td"]["scored_first"] == "LV" and final["first_td"]["likelier_scored"] is True
    ft.attach(final, lv, logged, {"g": ""})
    assert final["first_td"]["scored_first"] == "none" and final["first_td"]["likelier_scored"] is False
    ft.attach(final, lv, logged, {})
    assert final["first_td"]["scored_first"] is None and final["first_td"]["scored_reason"] == ft.NOT_ON_FILE
    assert logged["first_td"].get("scored_first") is None                # the log's entry is not touched
    assert ft.attach(dict(up), None)["first_td"] is None


@pytest.mark.snapshot
def test_the_live_model_is_the_tests_own_for_its_season():
    """The live chance for 2026 comes from the very fit the test's 2026
    walk-forward made (a stored number reproducing: snapshot)."""
    import warnings
    import nfl_model as nm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = nm.feature_frame()
        preds = nm.walk_forward(frame)
    lv = ft.live(frame, preds, 2026)
    stored = json.loads(tt.OUT.read_text())["models"][lv.arm]["2026"]
    assert lv.model.games == stored["games"]
    for k, v in stored["params"].items():
        assert lv.model.params[k] == pytest.approx(v, abs=1e-9)


# ---------------------------------------------------------------- the registered test

def test_the_registered_plan_is_the_plan_in_the_docstring():
    assert json.loads(tt.PLAN_FILE.read_text())["sha256"] == tt.plan_sha256()


def test_the_plan_states_its_arms_rule_and_power():
    plan = tt.plan_text()
    for words in ("A  constant", "M  the market", "O  our own model", "percentiles 1.25 and 98.75",
                  "mean d <= 0 in 2006-2015 alone and in 2016-2025 alone", "Smallest detectable effect",
                  "default_rng(20261223)", "What was seen before", "never a reason to ship"):
        assert words in plan
    assert "@@" not in plan
    assert tt.Z == pytest.approx(2.2414, abs=1e-4) and tt.ALPHA == 0.025


def test_the_three_way_power_is_power_checks_for_two_outcomes():
    import power_check as pc
    rng = np.random.default_rng(3)
    p0, p1, q = rng.uniform(0.2, 0.8, 50), rng.uniform(0.2, 0.8, 50), rng.uniform(0.2, 0.8, 50)
    two = tt.predicted_se3(np.column_stack([p0, 1 - p0]), np.column_stack([p1, 1 - p1]), np.column_stack([q, 1 - q]))
    assert two == pytest.approx(pc.predicted_se(p0.tolist(), p1.tolist(), q.tolist(), list(range(50))), rel=1e-9)


def test_the_rule_and_the_choice_between_arms():
    parts = {"a": {"rows": 5, "mean": -0.1}, "b": {"rows": 5, "mean": 0.0}}
    assert tt.rule(-0.001, parts)["pass"] is True
    assert tt.rule(0.0, parts)["pass"] is False
    assert tt.rule(-0.1, dict(parts, b={"rows": 5, "mean": 0.001}))["pass"] is False
    res = {"M": {"rule": {"pass": True}, "log_loss": 0.70}, "O": {"rule": {"pass": True}, "log_loss": 0.69}}
    assert tt.decide(res) == "O"
    res["O"]["rule"]["pass"] = False
    assert tt.decide(res) == "M"
    res["M"]["rule"]["pass"] = False
    assert tt.decide(res) is None


def test_the_bootstrap_uses_the_same_games_for_every_arm():
    d = np.arange(10, dtype=float)
    b = tt.bootstrap({"x": d, "y": d}, 10, resamples=600, seed=1, chunk=250)
    assert len(b["x"]) == 600 and np.array_equal(b["x"], b["y"])
    assert np.array_equal(b["x"], tt.bootstrap({"x": d}, 10, resamples=600, seed=1, chunk=250)["x"])


def test_the_result_on_file_follows_its_own_rule():
    r = json.loads(tt.OUT.read_text())
    assert r["plan_sha256"] == tt.plan_sha256()
    for arm in tt.FAMILY:
        x = r["results"][arm]
        again = tt.rule(x["pooled"]["hi"], x["parts"])
        assert again == x["rule"]
    assert r["verdict"]["ship"] == tt.decide(r["results"])
