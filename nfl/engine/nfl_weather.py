"""The weather at each NFL game: where it is played, the hours it is played,
and what the weather was - or was forecast to be - over those hours.

Source: Open-Meteo (free, no key; https://open-meteo.com), three of its APIs:

  reanalysis     archive-api      ERA5: what the weather was, every hour since
                                  1940 - the record the models are FITTED on
  forecast_day1  previous-runs    the forecast issued about a day before each
                                  hour (from 2024): what a forecast knew
                                  before kickoff - the record a test JUDGES on
  forecast       api              the latest forecast, for games to come

The game window: the kickoff's hour and the two after it (three hourly
values, UTC). Per game: the mean wind at 10 m (mph), the total precipitation
(mm, rain and melted snow) and the mean temperature (F) over the window.

Under a roof (the stadium's roof class "dome" or "retractable",
nfl_features.ROOFED - a retractable roof closes in bad weather) the inputs
are zero: no weather reaches the field. The weather is still stored.

`inputs()` turns stored weather into the model inputs:

  wind         mean wind, mph
  wind_strong  max(0, wind - 10): strong wind may bite harder
  rain         precipitation over the window, mm, capped at 10
  cold         max(0, 40 - temperature F)

Stored in nfl/data/weather.csv.gz: game_id, kind, wind_mph, precip_mm,
temp_f, lat, lon, fetched_at - one row per game and kind.
"""

import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
WEATHER = DATA / "weather.csv.gz"
UA = "lines-probe/1.0"
KINDS = ("reanalysis", "forecast_day1", "forecast")
URL = {"reanalysis": "https://archive-api.open-meteo.com/v1/archive",
       "forecast_day1": "https://previous-runs-api.open-meteo.com/v1/forecast",
       "forecast": "https://api.open-meteo.com/v1/forecast"}
VARS = ("wind_speed_10m", "precipitation", "temperature_2m")
SUFFIX = {"reanalysis": "", "forecast_day1": "_previous_day1", "forecast": ""}
WINDOW_HOURS = 3
STRONG_FROM = 10.0
RAIN_CAP = 10.0
COLD_BELOW = 40.0
INPUTS = ["wind", "wind_strong", "rain", "cold"]
ROOFED = ("dome", "retractable")
COLUMNS = ["game_id", "kind", "wind_mph", "precip_mm", "temp_f", "lat", "lon", "fetched_at"]
SPAN_DAYS = 13          # one request covers a venue's games within two weeks

# Where each stadium (the schedule's own name) is: latitude, longitude.
VENUES = {
    "3Com Park": (37.7136, -122.3863), "Candlestick Park": (37.7136, -122.3863), "Monster Park": (37.7136, -122.3863),
    "AT&T Stadium": (32.7473, -97.0945), "Cowboys Stadium": (32.7473, -97.0945), "Texas Stadium": (32.8400, -96.9110),
    "Acrisure Stadium": (40.4468, -80.0158), "Heinz Field": (40.4468, -80.0158),
    "Alamo Dome": (29.4170, -98.4789), "Allegiant Stadium": (36.0909, -115.1833),
    "Allianz Arena": (48.2188, 11.6247), "FC Bayern Munich Stadium": (48.2188, 11.6247),
    "Alltel Stadium": (30.3239, -81.6373), "EverBank Field": (30.3239, -81.6373), "EverBank Stadium": (30.3239, -81.6373),
    "Jacksonville Municipal Stadium": (30.3239, -81.6373), "TIAA Bank Stadium": (30.3239, -81.6373),
    "Arena Corinthians": (-23.5453, -46.4742), "Maracana Stadium": (-22.9121, -43.2302),
    "Arrowhead Stadium": (39.0489, -94.4839), "GEHA Field at Arrowhead Stadium": (39.0489, -94.4839),
    "Azteca Stadium": (19.3029, -99.1505), "Estadio Banorte": (19.3029, -99.1505),
    "Bank of America Stadium": (35.2258, -80.8528), "Ericsson Stadium": (35.2258, -80.8528),
    "Bernabeu": (40.4531, -3.6883),
    "Caesars Superdome": (29.9511, -90.0812), "Louisiana Superdome": (29.9511, -90.0812),
    "Mercedes-Benz Superdome": (29.9511, -90.0812),
    "CenturyLink Field": (47.5952, -122.3316), "Lumen Field": (47.5952, -122.3316), "Qwest Field": (47.5952, -122.3316),
    "Seahawks Stadium": (47.5952, -122.3316),
    "Cleveland Browns Stadium": (41.5061, -81.6995), "FirstEnergy Stadium": (41.5061, -81.6995),
    "Huntington Bank Field": (41.5061, -81.6995),
    "Deutsche Bank Park": (50.0686, 8.6455),
    "Dolphin Stadium": (25.9580, -80.2389), "Hard Rock Stadium": (25.9580, -80.2389),
    "Pro Player Stadium": (25.9580, -80.2389), "Sun Life Stadium": (25.9580, -80.2389),
    "Edward Jones Dome": (38.6328, -90.1885),
    "Empower Field at Mile High": (39.7439, -105.0201), "Invesco Field at Mile High": (39.7439, -105.0201),
    "Sports Authority Field at Mile High": (39.7439, -105.0201),
    "FedExField": (38.9078, -76.8645), "Northwest Stadium": (38.9078, -76.8645),
    "Ford Field": (42.3400, -83.0456),
    "Georgia Dome": (33.7577, -84.4008), "Mercedes-Benz Stadium": (33.7554, -84.4008),
    "Giants Stadium": (40.8135, -74.0745), "MetLife Stadium": (40.8135, -74.0745),
    "New Meadowlands Stadium": (40.8135, -74.0745),
    "Gillette Stadium": (42.0909, -71.2643),
    "Highmark Stadium": (42.7738, -78.7870), "New Era Field": (42.7738, -78.7870),
    "Ralph Wilson Stadium": (42.7738, -78.7870),
    "Hubert H. Humphrey Metrodome": (44.9737, -93.2581), "Mall of America Field": (44.9737, -93.2581),
    "U.S. Bank Stadium": (44.9736, -93.2575), "TCF Bank Stadium": (44.9765, -93.2246),
    "LP Field": (36.1665, -86.7713), "Nissan Stadium": (36.1665, -86.7713), "The Coliseum": (36.1665, -86.7713),
    "Lambeau Field": (44.5013, -88.0622), "Levi's Stadium": (37.4030, -121.9700),
    "Lincoln Financial Field": (39.9008, -75.1675), "Veterans Stadium": (39.9067, -75.1711),
    "Los Angeles Memorial Coliseum": (34.0141, -118.2879), "SoFi Stadium": (33.9535, -118.3392),
    "StubHub Center": (33.8644, -118.2611),
    "Lucas Oil Stadium": (39.7601, -86.1639), "RCA Dome": (39.7639, -86.1631),
    "M&T Bank Stadium": (39.2780, -76.6227), "Ravens Stadium": (39.2780, -76.6227),
    "McAfee Coliseum": (37.7516, -122.2005), "Network Associates Coliseum": (37.7516, -122.2005),
    "O.co Coliseum": (37.7516, -122.2005), "Oakland-Alameda County Coliseum": (37.7516, -122.2005),
    "Ring Central Coliseum": (37.7516, -122.2005),
    "Melbourne Cricket Ground": (-37.8200, 144.9834),
    "Memorial Stadium (Champaign)": (40.0992, -88.2360),
    "NRG Stadium": (29.6847, -95.4107), "Reliant Stadium": (29.6847, -95.4107),
    "Paul Brown Stadium": (39.0955, -84.5161), "Paycor Stadium": (39.0955, -84.5161),
    "Qualcomm Stadium": (32.7831, -117.1196), "Raymond James Stadium": (27.9759, -82.5033),
    "Rogers Centre": (43.6414, -79.3894), "Soldier Field": (41.8623, -87.6167),
    "Stade de France": (48.9244, 2.3601),
    "State Farm Stadium": (33.5276, -112.2626), "University of Phoenix Stadium": (33.5276, -112.2626),
    "Sun Devil Stadium": (33.4264, -111.9325), "Tiger Stadium (LSU)": (30.4120, -91.1838),
    "Tottenham Hotspur Stadium": (51.6043, -0.0664), "Tottenham Stadium": (51.6043, -0.0664),
    "Twickenham Stadium": (51.4560, -0.3415), "Wembley Stadium": (51.5560, -0.2795),
}


def window(kickoff):
    """The game window's hours (UTC, naive): the kickoff's hour and the two after."""
    k = pd.Timestamp(kickoff).floor("h")
    return [k + pd.Timedelta(hours=h) for h in range(WINDOW_HOURS)]


def _get(url, params, tries=5):
    q = url + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            req = urllib.request.Request(q, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(min(60, 5 * 2 ** i))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(min(60, 5 * 2 ** i))
    raise RuntimeError(f"Open-Meteo did not answer: {url}")


def _hourly(kind, lat, lon, start, end):
    """{hour (naive UTC Timestamp): (wind mph, precip mm, temp F)} for
    start..end (dates)."""
    sfx = SUFFIX[kind]
    params = {"latitude": lat, "longitude": lon, "hourly": ",".join(v + sfx for v in VARS),
              "wind_speed_unit": "mph", "temperature_unit": "fahrenheit", "precipitation_unit": "mm",
              "timezone": "GMT", "start_date": str(start), "end_date": str(end)}
    j = _get(URL[kind], params)
    h = j.get("hourly") or {}
    times = pd.to_datetime(h.get("time") or [])
    cols = [h.get(v + sfx) or [None] * len(times) for v in VARS]
    return {t: tuple(c[i] for c in cols) for i, t in enumerate(times)}


def summarise(hours, kickoff):
    """The window's mean wind, total precipitation and mean temperature, or
    None where any hour is missing."""
    vals = [hours.get(t) for t in window(kickoff)]
    if any(v is None or any(x is None for x in v) for v in vals):
        return None
    w, p, t = (np.array([v[i] for v in vals], float) for i in range(3))
    return float(w.mean()), float(p.sum()), float(t.mean())


def _groups(dates):
    """Split sorted dates into runs no longer than SPAN_DAYS days."""
    out, cur = [], []
    for d in sorted(set(dates)):
        if cur and (d - cur[0]).days > SPAN_DAYS:
            out.append(cur)
            cur = []
        cur.append(d)
    if cur:
        out.append(cur)
    return out


def fetch(games, kind, log=print, pause=0.2, workers=6):
    """Weather of `kind` for `games` (game_id, kickoff, stadium): a frame in
    COLUMNS. A game whose venue is not in VENUES, or whose window is not
    (yet) on file, is left out - and logged."""
    rows, missing = [], []
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    g = games[["game_id", "kickoff", "stadium"]].copy()
    g["kickoff"] = pd.to_datetime(g["kickoff"])
    unknown = sorted(set(g["stadium"].dropna()) - set(VENUES))
    if unknown:
        log(f"   weather: no coordinates for {unknown}")
    def venue(item):
        stadium, at = item
        lat, lon = VENUES[stadium]
        days = {}
        for r in at.itertuples():
            for t in window(r.kickoff):
                days.setdefault(t.date(), []).append(r.game_id)
        hours = {}
        for run in _groups(days):
            hours.update(_hourly(kind, lat, lon, run[0], run[-1]))
            time.sleep(pause)
        return stadium, at, lat, lon, hours

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(venue, list(g[g["stadium"].isin(set(VENUES))].groupby("stadium"))))
    for stadium, at, lat, lon, hours in done:
        for r in at.itertuples():
            s = summarise(hours, r.kickoff)
            if s is None:
                missing.append(r.game_id)
                continue
            rows.append({"game_id": r.game_id, "kind": kind, "wind_mph": round(s[0], 2), "precip_mm": round(s[1], 2),
                         "temp_f": round(s[2], 1), "lat": lat, "lon": lon, "fetched_at": stamp})
    if missing:
        log(f"   weather ({kind}): {len(missing)} games with an hour not on file")
    return pd.DataFrame(rows, columns=COLUMNS)


def load(path=WEATHER):
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path)


def save(frame, path=WEATHER):
    """Merge `frame` into the store: one row per (game_id, kind), the newest
    fetch kept - except a day-ahead forecast or reanalysis already stored,
    which never changes once on file."""
    old = load(path)
    keep_old = old[old["kind"].isin(("reanalysis", "forecast_day1"))]
    new = frame[~frame.set_index(["game_id", "kind"]).index.isin(keep_old.set_index(["game_id", "kind"]).index)]
    both = pd.concat([old, new], ignore_index=True)
    both = both.drop_duplicates(["game_id", "kind"], keep="last").sort_values(["game_id", "kind"])
    both.to_csv(path, index=False, compression="gzip")
    return both


def inputs(game_ids, roofed, store, kind):
    """The model inputs (INPUTS) for `game_ids` from `store` rows of `kind`;
    `roofed` (aligned bool array) zeroes a game under a roof. A game in the
    open with no weather of that kind is NaN."""
    w = store[store["kind"] == kind].drop_duplicates("game_id", keep="last").set_index("game_id")
    j = w.reindex(list(game_ids))
    wind = j["wind_mph"].to_numpy(float)
    out = pd.DataFrame({
        "wind": wind,
        "wind_strong": np.maximum(0.0, wind - STRONG_FROM),
        "rain": np.minimum(j["precip_mm"].to_numpy(float), RAIN_CAP),
        "cold": np.maximum(0.0, COLD_BELOW - j["temp_f"].to_numpy(float)),
    })
    out.loc[np.asarray(roofed, bool), INPUTS] = 0.0
    return out


def roofed_of(frame):
    return frame["roof_class"].isin(ROOFED).to_numpy()


def game_inputs(game_id, roof_class, store, kind="forecast"):
    """INPUTS for one game: 0 under a roof, `kind`'s weather in the open,
    None for a game in the open with none on file."""
    w = inputs([game_id], [roof_class in ROOFED], store, kind).iloc[0]
    vals = w[INPUTS].to_numpy(float)
    return {c: float(v) for c, v in zip(INPUTS, vals)} if np.isfinite(vals).all() else None


# The touchdown model's weather columns (experiments/weather_td_test2.py):
# INPUTS, and wind and rain again for receivers, so a receiver can lose more
# than a runner.
RECEIVERS = ("WR", "TE")
TD_INPUTS = INPUTS + ["rec_wind", "rec_rain"]


def td_columns(positions, w):
    """{TD_INPUTS column: array} for rows of `positions` from INPUTS `w`
    (a frame of aligned rows, or one game's dict)."""
    rec = pd.Series(positions).isin(RECEIVERS).to_numpy(float)
    out = {c: np.broadcast_to(np.asarray(w[c], float), rec.shape).copy() for c in INPUTS}
    out["rec_wind"] = out["wind"] * rec
    out["rec_rain"] = out["rain"] * rec
    return out


TESTS = {"total": ("experiments/weather_test.json", lambda r: r["arms"]["total"]["verdict"]),
         "td": ("experiments/weather_td_test2.json", lambda r: r["verdict"])}


def verdicts(root=Path(__file__).resolve().parent):
    """week.json's "weather_model": for the total and the touchdown chances,
    which pre-registered test measured them and its verdict, read from the
    result files (None where a file is missing)."""
    out = {}
    for k, (rel, read) in TESTS.items():
        path = root / rel
        try:
            verdict = read(json.loads(path.read_text()))
        except (OSError, KeyError, ValueError):
            verdict = None
        out[k] = {"test": f"nfl/engine/{rel.replace('.json', '.py')}", "verdict": verdict}
    return out


def played_open_air(frame, seasons, before=None):
    """Games of `seasons` (inclusive pair) in the open (not under a roof),
    kicked off before `before` (default now)."""
    before = pd.Timestamp(before or datetime.now(timezone.utc).replace(tzinfo=None))
    sel = frame["season"].between(*seasons) & ~frame["roof_class"].isin(ROOFED) \
        & (pd.to_datetime(frame["kickoff"]) < before)
    return frame.loc[sel, ["game_id", "kickoff", "stadium", "season"]]


def backfill(kind, seasons, before=None, log=print):
    """Fetch and store `kind` weather for the open-air games of `seasons`
    not stored yet."""
    import nfl_model as nm
    frame = nm.feature_frame()
    todo = played_open_air(frame, seasons, before)
    have = load()
    have = set(have.loc[have["kind"] == kind, "game_id"])
    todo = todo[~todo["game_id"].isin(have)]
    log(f"   weather ({kind}): {len(todo)} open-air games to fetch, seasons {seasons[0]}-{seasons[1]}")
    for season, part in todo.groupby("season"):
        got = fetch(part, kind, log=log)
        save(got)
        log(f"   weather ({kind}): {season}: {len(got)} of {len(part)} stored")


FORECAST_DAYS = 15      # Open-Meteo forecasts 16 days ahead; a day's margin
ERA5_LAG_DAYS = 6       # the reanalysis lags by about five days


def refresh(frame, now, slate_ids=(), log=print):
    """One run's weather: the latest forecast for the open-air games of
    `slate_ids` still to kick off within FORECAST_DAYS (overwriting the last
    fetch - the newest before kickoff is kept), and, for played open-air
    games not stored yet, the day-ahead forecast and (once old enough) the
    reanalysis. Returns the store. Never raises: a failure is logged and
    the stored weather is kept."""
    now = pd.Timestamp(now)
    kick = pd.to_datetime(frame["kickoff"])
    open_air = ~frame["roof_class"].isin(ROOFED)
    try:
        soon = frame[open_air & frame["game_id"].isin(set(slate_ids)) & (kick > now)
                     & (kick <= now + pd.Timedelta(days=FORECAST_DAYS))]
        if len(soon):
            got = fetch(soon, "forecast", log=log)
            save(got)
            log(f"   weather: forecast for {len(got)} of {len(soon)} open-air games")
    except Exception as err:            # never stops a card going out
        log(f"   [weather] forecast failed, the last one kept: {err}")
    have = load()
    for kind, older in (("forecast_day1", pd.Timedelta(0)), ("reanalysis", pd.Timedelta(days=ERA5_LAG_DAYS))):
        try:
            done = set(have.loc[have["kind"] == kind, "game_id"])
            todo = frame[open_air & frame["played"] & (kick < now - older) & (frame["season"] >= FIRST[kind])
                         & ~frame["game_id"].isin(done)]
            if len(todo):
                got = fetch(todo, kind, log=log)
                have = save(got)
                log(f"   weather: {kind} for {len(got)} of {len(todo)} played open-air games")
        except Exception as err:
            log(f"   [weather] {kind} failed, kept as it was: {err}")
    return load()


FIRST = {"forecast_day1": 2024, "reanalysis": 2002}


def card(game_id, roof_class, store):
    """What a game's card shows: under a roof, or the latest forecast on
    file for its window (kind "forecast"; for a played game, the last one
    fetched before kickoff, else the one issued the day before) - else why
    there is none."""
    if roof_class in ROOFED:
        return {"roofed": True, "roof": roof_class}
    mine = store[store["game_id"] == game_id]
    w = mine[mine["kind"] == "forecast"]
    source = "Open-Meteo forecast"
    if not len(w):
        w, source = mine[mine["kind"] == "forecast_day1"], "Open-Meteo forecast issued the day before"
    if not len(w):
        return {"roofed": False, "missing": "no forecast on file yet: Open-Meteo forecasts 16 days ahead"}
    r = w.iloc[-1]
    return {"roofed": False, "source": source, "wind_mph": round(float(r["wind_mph"]), 1),
            "precip_mm": round(float(r["precip_mm"]), 1), "temp_f": round(float(r["temp_f"])),
            "fetched_at": r["fetched_at"], "window_hours": WINDOW_HOURS}


# ---------------------------------------------------------------- the game total

# The owner's choice (2026-12-25, after experiments/weather_test.py FAILED -
# see its notes): the model's game total reads the weather anyway, labelled.
# The rule is the test's candidate exactly: nfl_model's total ridge
# (StandardScaler + Ridge, nfl_model.RIDGE_ALPHA) on nfl_features.
# TOTAL_FEATURES plus INPUTS, fitted on the played games of
# nfl_backtest.TRAIN_FROM to the season before with the reanalysis (an
# open-air game without one enters at 0), and read with the latest forecast
# (a game under a roof at 0). A game in the open with no forecast on file
# keeps nfl_model's total without weather.
RECORD_FROM = FIRST["forecast_day1"]     # the first season a forecast from before kickoff is on file


def _total_x(frame, w):
    import nfl_features as nf
    import nfl_model as nm
    return np.column_stack([nm._x(frame, nf.TOTAL_FEATURES), np.nan_to_num(w[INPUTS].to_numpy(float), nan=0.0)])


def fit_total(frame, season, store):
    """The weather total's ridge for `season`: fitted on frame's played games
    of nfl_backtest.TRAIN_FROM to season - 1, with the reanalysis."""
    import nfl_backtest as bt
    import nfl_model as nm
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    train = frame[frame["played"] & frame["season"].between(bt.TRAIN_FROM, season - 1)]
    w = inputs(train["game_id"], roofed_of(train), store, "reanalysis")
    model = make_pipeline(StandardScaler(), Ridge(alpha=nm.RIDGE_ALPHA))
    return model.fit(_total_x(train, w), train["total"].astype(float).to_numpy())


def total_for(model, rows, store, kind="forecast"):
    """The weather total for `rows` (frame rows) with `kind`'s weather; NaN
    for a game in the open with none on file."""
    w = inputs(rows["game_id"], roofed_of(rows), store, kind)
    pred = model.predict(_total_x(rows, w))
    pred[~np.isfinite(w[INPUTS].to_numpy(float)).all(axis=1)] = np.nan
    return pred


def total_record(frame, store, last_season, edges=(0, 1.5, 3)):
    """The weather total's side of the closing total, as nfl_backtest.
    line_report() reads nfl_model's: each season from RECORD_FROM to
    `last_season` read with the forecast issued the day before kickoff, by
    a fit on the seasons before it. {"<first>-<last>": {edge: {bets,
    hit_rate}}}, or {} before any such game is played."""
    import nfl_backtest as bt
    pred = pd.Series(np.nan, index=frame.index)
    for season in range(RECORD_FROM, last_season + 1):
        rows = frame[(frame["season"] == season) & frame["played"]]
        before = frame["played"] & frame["season"].between(bt.TRAIN_FROM, season - 1)
        if len(rows) and before.any():
            pred.loc[rows.index] = total_for(fit_total(frame, season, store), rows, store, "forecast_day1")
    if not pred.notna().any():
        return {}
    return bt.line_report(frame, pred, frame["total_line"], frame["total"],
                          periods=((RECORD_FROM, last_season),), edges=edges)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Backfill the game-day weather store")
    ap.add_argument("kind", choices=KINDS[:2])
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--before", default=None, help="only games kicked off before this UTC time")
    a = ap.parse_args()
    backfill(a.kind, (a.first, a.last), a.before)
