"""nfl_weather: the stored game-day weather, the inputs the models read, and
the weather the game total and the touchdown chances read live."""

import json

import numpy as np
import pandas as pd
import pytest

import nfl_backtest as bt
import nfl_features as nf
import nfl_predict as npred
import nfl_td as ntd
import nfl_weather as nw


def _store(rows):
    return pd.DataFrame([dict(zip(nw.COLUMNS, r)) for r in rows], columns=nw.COLUMNS)


STORE = _store([
    ("G1", "reanalysis", 20.0, 12.0, 30.0, 0, 0, "t"),
    ("G1", "forecast", 18.0, 2.5, 35.0, 0, 0, "2026-12-25T05:00:00Z"),
    ("G2", "forecast_day1", 6.0, 0.0, 60.0, 0, 0, "2026-12-24T05:00:00Z"),
])


def test_inputs_read_wind_rain_and_cold_zero_under_a_roof_and_nan_when_missing():
    w = nw.inputs(["G1", "G3", "G1"], [False, False, True], STORE, "reanalysis")
    assert list(w.columns) == nw.INPUTS
    assert w.iloc[0].tolist() == [20.0, 10.0, nw.RAIN_CAP, 10.0]       # strong from 10 mph, rain capped, 40F - 30F
    assert w.iloc[1].isna().all()                                       # open air, none on file: missing, not 0
    assert (w.iloc[2] == 0).all()                                       # under a roof: no weather on the field


def test_one_games_inputs_and_the_touchdown_columns():
    assert nw.game_inputs("G1", "outdoors", STORE) == {"wind": 18.0, "wind_strong": 8.0, "rain": 2.5, "cold": 5.0}
    assert nw.game_inputs("G1", "dome", STORE) == dict.fromkeys(nw.INPUTS, 0.0)
    assert nw.game_inputs("G3", "outdoors", STORE) is None
    cols = nw.td_columns(["WR", "RB", "TE"], {"wind": 18.0, "wind_strong": 8.0, "rain": 2.5, "cold": 5.0})
    assert set(cols) == set(nw.TD_INPUTS)
    assert cols["wind"].tolist() == [18.0] * 3
    assert cols["rec_wind"].tolist() == [18.0, 0.0, 18.0] and cols["rec_rain"].tolist() == [2.5, 0.0, 2.5]


def test_the_card_shows_the_latest_forecast_else_the_day_before_else_why_none():
    assert nw.card("G1", "retractable", STORE) == {"roofed": True, "roof": "retractable"}
    c = nw.card("G1", "outdoors", STORE)
    assert c["source"] == "Open-Meteo forecast" and c["wind_mph"] == 18.0 and c["temp_f"] == 35
    assert c["window_hours"] == nw.WINDOW_HOURS
    assert nw.card("G2", "outdoors", STORE)["source"] == "Open-Meteo forecast issued the day before"
    assert "no forecast on file" in nw.card("G3", "outdoors", STORE)["missing"]


def test_the_store_never_replaces_a_stored_day_ahead_forecast_or_reanalysis(tmp_path):
    path = tmp_path / "w.csv.gz"
    STORE.to_csv(path, index=False)
    nw.save(_store([("G1", "reanalysis", 1.0, 0, 50, 0, 0, "x"), ("G1", "forecast", 3.0, 0, 50, 0, 0, "y")]), path)
    got = nw.load(path).set_index(["game_id", "kind"])
    assert got.loc[("G1", "reanalysis"), "wind_mph"] == 20.0           # kept
    assert got.loc[("G1", "forecast"), "wind_mph"] == 3.0              # the newest forecast


def _frame(n_seasons=3, per=40, seed=0):
    """A small game frame: the total falls with the wind in the open."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(bt.TRAIN_FROM, bt.TRAIN_FROM + n_seasons):
        for i in range(per):
            rows.append({"game_id": f"{s}_{i}", "season": s, "played": True,
                         "roof_class": "dome" if i % 4 == 0 else "outdoors",
                         **{c: rng.normal() for c in nf.TOTAL_FEATURES}})
    f = pd.DataFrame(rows)
    wind = rng.uniform(0, 25, len(f))
    store = _store([(g, k, w, 0.0, 60.0, 0, 0, "t") for g, w in zip(f["game_id"], wind)
                    for k in ("reanalysis", "forecast_day1", "forecast")])
    open_ = f["roof_class"] != "dome"
    f["total"] = 44 + 3 * f["pts_for_sum"] - 0.5 * wind * open_ + rng.normal(0, 3, len(f))
    f["total_line"] = 44 + 3 * f["pts_for_sum"]
    return f, store


def test_the_weather_total_is_the_tests_rule_and_a_game_without_a_forecast_has_none():
    f, store = _frame()
    last = int(f["season"].max())
    model = nw.fit_total(f, last, store)
    rows = f[f["season"] == last]
    pred = nw.total_for(model, rows, store)
    # The rule: the total ridge on TOTAL_FEATURES + INPUTS, the reanalysis in the fit.
    import nfl_model as nm
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    train = f[f["season"] < last]
    xw = nw.inputs(train["game_id"], nw.roofed_of(train), store, "reanalysis")[nw.INPUTS].to_numpy(float)
    ref = make_pipeline(StandardScaler(), Ridge(alpha=nm.RIDGE_ALPHA)).fit(
        np.column_stack([nm._x(train, nf.TOTAL_FEATURES), xw]), train["total"])
    xt = nw.inputs(rows["game_id"], nw.roofed_of(rows), store, "forecast")[nw.INPUTS].to_numpy(float)
    assert np.allclose(pred, ref.predict(np.column_stack([nm._x(rows, nf.TOTAL_FEATURES), xt])))
    # An open-air game with no forecast on file: none (the card keeps the total without weather).
    gone = store[~((store["game_id"] == rows["game_id"].iloc[1]) & (store["kind"] == "forecast"))]
    assert rows["roof_class"].iloc[1] == "outdoors" and np.isnan(nw.total_for(model, rows, gone)[1])
    # Its record: the side of the closing total, by the gaps nfl_backtest reads.
    shifted = f.assign(season=f["season"] + nw.RECORD_FROM - 1 - bt.TRAIN_FROM)      # one season before RECORD_FROM
    rec = nw.total_record(shifted, store, nw.RECORD_FROM + 1)
    period = f"{nw.RECORD_FROM}-{nw.RECORD_FROM + 1}"
    assert list(rec) == [period] and set(rec[period]) == {"0", "1.5", "3"}
    assert rec[period]["0"]["bets"] == int(((shifted["season"] >= nw.RECORD_FROM)
                                            & (shifted["total"] != shifted["total_line"])).sum())
    assert nw.total_record(f[f["season"] < 0], store, nw.RECORD_FROM) == {}


def test_the_game_reads_the_weather_total_and_its_side_keeping_the_total_without():
    class M:
        def predict(self, x):
            return np.array([40.0])
    row = pd.Series({"game_id": "G1", "roof_class": "outdoors", **{c: 0.0 for c in nf.TOTAL_FEATURES}})
    game = {"model_total": 46.0, "market_total": 44.5, "total_pick": {"side": "OVER", "line": 44.5, "edge": 1.5}}
    npred.weather_total(game, row, M(), STORE)
    assert game["model_total"] == 40.0 and game["model_total_no_weather"] == 46.0 and game["total_weather"] is True
    assert game["total_pick"] == {"side": "UNDER", "line": 44.5, "edge": 4.5}
    # No forecast for a game in the open: the total without weather, flagged so.
    game = {"model_total": 46.0, "market_total": 44.5, "total_pick": {"side": "OVER", "line": 44.5, "edge": 1.5}}
    npred.weather_total(game, row.copy().replace({"G1": "G3"}), M(), STORE)
    assert game["model_total"] == 46.0 and game["total_weather"] is False and game["total_pick"]["side"] == "OVER"
    npred.weather_total(game, row, None, STORE)
    assert game["total_weather"] is False


def test_the_touchdown_chances_read_the_weather_learner_only_with_the_games_weather(monkeypatch):
    seen = {}

    class Base:
        def predict(self, rows):
            seen["base"] = True
            return np.full(len(rows), 0.3)

    class Wx:
        def predict(self, rows):
            seen["wx"] = rows[nw.TD_INPUTS].to_numpy(float)
            return np.full(len(rows), 0.2)

    class P:
        def __init__(self, pos):
            self.name, self.position, self.ew, self.snap = pos, pos, (3.0, 4.0), 0.8
            self.season, self.season_tds, self.season_games, self.team = 2026, 1, 5, "KC"

    pool = [("w1", P("WR")), ("r1", P("RB"))]
    monkeypatch.setattr(ntd, "candidates", lambda *a, **k: pool)
    monkeypatch.setattr(ntd, "listed_for", lambda *a, **k: None)
    monkeypatch.setattr(ntd, "_live_frame", lambda live, team, entries, *a: pd.DataFrame(
        {"position": [pos for _, pos, _ in entries], "x": 1.0}))
    w = {"wind": 20.0, "wind_strong": 10.0, "rain": 3.0, "cold": 0.0}
    live = ntd.TdLive(2026, Base(), {}, Wx())
    got = ntd.predict_team(live, "KC", 24.0, True, game_id="G1", weather=w)
    assert [c["prob"] for c in got] == [0.2, 0.2] and "base" not in seen
    assert seen["wx"][:, nw.TD_INPUTS.index("rec_wind")].tolist() == [20.0, 0.0]     # the receiver's wind only
    assert seen["wx"][:, nw.TD_INPUTS.index("wind")].tolist() == [20.0, 20.0]
    # No weather for the game (open air, no forecast), or no weather learner: MODEL's chances.
    assert [c["prob"] for c in ntd.predict_team(live, "KC", 24.0, True, game_id="G1")] == [0.3, 0.3]
    no_wx = ntd.TdLive(2026, Base(), {})
    assert [c["prob"] for c in ntd.predict_team(no_wx, "KC", 24.0, True, game_id="G1", weather=w)] == [0.3, 0.3]
    assert ntd.WEATHER_FEATURES == ntd.FEATURES + nw.TD_INPUTS


def test_the_verdicts_come_from_the_result_files(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "weather_test.json").write_text(json.dumps({"arms": {"total": {"verdict": "FAIL"}}}))
    v = nw.verdicts(tmp_path)
    assert v["total"] == {"test": "nfl/engine/experiments/weather_test.py", "verdict": "FAIL"}
    assert v["td"]["verdict"] is None                                    # no file: no verdict, never a guess
    shipped = nw.verdicts()
    assert shipped["total"]["verdict"] == json.loads(
        (nw.Path(nw.__file__).parent / "experiments" / "weather_test.json").read_text())["arms"]["total"]["verdict"]
