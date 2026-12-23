"""G1-05: the closing price beside every graded NFL pick.

Once a game is final, its pick gets, from nflverse's schedule
(games.csv.gz's home and away moneylines, which nflverse fills with the
closing line):

    close_prob     the home side's closing chance, the bookmakers' cut removed
                   (nfl_odds._no_vig, the rule the logged market_prob uses)
    close_source   where it came from
    price_age_h    hours from the logged market price's own time (market.as_of)
                   to kickoff - how old the price behind the pick was
    first_age_h    the same for the first logged price (first.price_as_of)
and, where one is missing, close_reason / price_age_reason instead - never a
made-up number. These are graded facts like `final`: written once and kept,
never read by a model. Nothing here is shown on the phone: the record that
reads them is performance.json's track_record.close_record.

The forward test registered on them (experiments/close_move_forward.py) asks
whether the price moved toward our raw model between the first logged price
and kickoff.
"""
import sys
from pathlib import Path

import pandas as pd

import nfl_odds as no

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import forward_status  # noqa: E402

FORWARD = Path(__file__).resolve().parent / "experiments" / "close_move_forward.py"

CLOSE_SOURCE = "nflverse schedule (games.csv.gz): closing moneylines, cut removed"
NO_CLOSE = "nflverse's schedule has no closing moneyline for this game"
NO_PRICE_TIME = "the logged price has no time of its own (the schedule's posted line)"
NO_FIRST = "no first price was kept for this pick"
# F1-02's coverage target: 240 of 272 regular-season games with a close.
COVERAGE_TARGET = 240 / 272


def closes(games):
    """{game_id: the home side's no-vig closing chance} for every played game
    with both moneylines."""
    out = {}
    if games is None or not len(games):
        return out
    for g in games[games["played"]].itertuples(index=False):
        h, a = getattr(g, "home_ml", None), getattr(g, "away_ml", None)
        if h is not None and a is not None and pd.notna(h) and pd.notna(a):
            out[g.game_id] = no._no_vig(h, a)
    return out


def _hours(at, kickoff):
    try:
        a, k = pd.Timestamp(at), pd.Timestamp(kickoff)
    except (TypeError, ValueError):
        return None
    if pd.isna(a) or pd.isna(k):
        return None
    a = a.tz_localize("UTC") if a.tzinfo is None else a
    k = k.tz_localize("UTC") if k.tzinfo is None else k
    return round((k - a).total_seconds() / 3600.0, 2)


def attach(log, games):
    """Write the close fields onto every graded pick that has none yet (a
    close_reason is looked at again: nflverse may fill a line later).
    Returns how many picks gained a close."""
    close = closes(games)
    played = set(games.loc[games["played"], "game_id"]) if games is not None and len(games) else set()
    gained = 0
    for gid, p in log.get("picks", {}).items():
        if not p.get("final") or p.get("close_prob") is not None or gid not in played:
            continue
        c = close.get(gid)
        if c is None:
            p["close_reason"] = NO_CLOSE
        else:
            p["close_prob"], p["close_source"] = c, CLOSE_SOURCE
            p.pop("close_reason", None)
            gained += 1
        at = (p.get("market") or {}).get("as_of")
        age = _hours(at, p.get("kickoff")) if at else None
        if age is None:
            p["price_age_h"], p["price_age_reason"] = None, NO_PRICE_TIME
        else:
            p["price_age_h"] = age
            p.pop("price_age_reason", None)
        first = p.get("first") or {}
        fa = _hours(first.get("price_as_of"), p.get("kickoff")) if first.get("price_as_of") else None
        p["first_age_h"] = fa
        if fa is None:
            p["first_age_reason"] = first.get("reason") or NO_FIRST
        else:
            p.pop("first_age_reason", None)
    return gained


def record(log):
    """performance.json's close_record: per season, the regular-season and
    other graded games, how many have a close and why the rest do not, and
    the median age of the logged price at kickoff - coverage only. The
    forward test's slope is not computed here: it is read once, at its end
    date, by its registered runner."""
    seasons = {}
    for p in log.get("picks", {}).values():
        if not p.get("final") or p.get("void") or p.get("season") is None:
            continue
        s = seasons.setdefault(int(p["season"]), {"season": int(p["season"]), "graded": 0, "with_close": 0,
                                                  "regular": {"graded": 0, "with_close": 0},
                                                  "missing": {}, "price_age_h": []})
        has = p.get("close_prob") is not None
        s["graded"] += 1
        s["with_close"] += has
        if (p.get("game_type") or "REG") == "REG":
            s["regular"]["graded"] += 1
            s["regular"]["with_close"] += has
        if not has:
            why = p.get("close_reason") or "not looked up yet"
            s["missing"][why] = s["missing"].get(why, 0) + 1
        if p.get("price_age_h") is not None:
            s["price_age_h"].append(float(p["price_age_h"]))
    out = []
    for k in sorted(seasons):
        s = seasons[k]
        ages = sorted(s.pop("price_age_h"))
        s["median_price_age_h"] = ages[len(ages) // 2] if ages else None
        reg = s["regular"]
        reg["share"] = reg["with_close"] / reg["graded"] if reg["graded"] else None
        out.append(s)
    return {"source": CLOSE_SOURCE, "target_share": COVERAGE_TARGET,
            "target": "at least 240 of 272 regular-season games a season with a close, every gap with its reason",
            "by_season": out,
            # G1-05's forward test: registered, then judged once after the 2027 regular season.
            "forward_test": forward_status.status(FORWARD),
            "note": "graded facts beside each pick, never a model input and not shown on the phone"}
