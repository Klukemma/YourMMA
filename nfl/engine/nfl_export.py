"""The NFL app's data files: week.json, teams.json, performance.json, history.json.

Shapes are the contract with nfl/app/app.js; tests/test_nfl_export.py pins
them. The MMA export's rules carry over unchanged:

  * NaN and infinity become null (allow_nan=False would otherwise crash the
    build, and a bare NaN makes JSON.parse throw on the phone - a blank
    screen). A missing number prints as a dash, never as 0 or 50%.
  * Every payload carries `schema` and `generated`.
  * Every caveat the reader sees is written here, in one place - the
    same-game tickets' words are assembled here (sgp_block) from the rule's
    own wording in nfl_sgp and nfl_sgp2, so the app and the rule cannot
    drift apart.
"""

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import nfl_close
import nfl_data as nd
import nfl_odds as no
import nfl_sgp as sgp
import nfl_sgp2 as sgp2
import nfl_sgp_links as sgp_links
import nfl_sgp3 as sgp3

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import market_record  # noqa: E402  (shared/market_record.py: the same scorer as soccer's)
import expected_range  # noqa: E402  (shared/expected_range.py: G1-20, the same range in every app)
import upset_record as upsets  # noqa: E402  (shared/upset_record.py: the Upsets filter's past record)

APP = nd.NFL / "app"
APP_DATA = APP / "data"
SCHEMA = 1
SGP_HISTORY = nd.DATA / "sgp_backtest.json"      # experiments/nfl_sgp_backtest.py writes it
SGP2_HISTORY = nd.DATA / "sgp2_backtest.json"    # experiments/nfl_sgp2_backtest.py writes it

CAVEATS = {
    "model": (
        "The pick is the model blended with the betting market. The market is "
        "hard to beat in the NFL: across 2016-2025 the blend picked {acc} of "
        "winners against the closing favourite's {mkt}, and betting the model "
        "where it disagreed with the price lost money. Treat a pick as an "
        "opinion with a measured hit rate, not an edge."),
    "tiers": (
        "STRONG, SOLID, LEAN and TOSS-UP are bands of the pick's probability. "
        "The percentage beside each is how often picks in that band won in "
        "2016-2025 - measured, not promised."),
    "value_off": (
        "No game is labelled a bet: backing the model where it disagreed with "
        "the closing moneyline did not make money in 2016-2025 at any edge "
        "tested."),
    "lines": (
        "Model line and model total are the model's own numbers beside the "
        "market's. Taking the model's side against the closing spread won "
        "{ats} of 2016-2025 games and against the total {tot}; -110 needs "
        "52.4% to break even."),
    "injuries": (
        "Injury report from the league's official practice reports via "
        "nflverse. The pick reads only who starts at quarterback. The "
        "touchdown chances and projected yards count the carries and targets "
        "of teammates listed Out or Doubtful; players on injured reserve are "
        "not on the report and are not counted."),
    "players": (
        "Most valuable on offence is ranked by expected points added (EPA) this "
        "season - the points a player's plays added above an average play in "
        "the same situation; defenders by sacks, takeaways, passes defended and "
        "tackles for loss. A listed player who is out or doubtful - or the most "
        "valuable player questionable - is flagged at the top of the game, from "
        "the official injury report and the weekly roster. Shown, not applied: "
        "only the starting quarterback moves the pick."),
    "news": (
        "Headlines from public NFL news feeds that name one of the two teams or "
        "their players, published before kickoff. Shown, not applied."),
    "qb": (
        "The quarterback the model assumes is the one the schedule projects "
        "to start. If the injury report says he is out, the number above does "
        "not know yet."),
    # Beside each scorer's odds in the TD lists (nfl_odds.td_price).
    "td_odds": no.TD_ODDS_NOTE,
}

# The regular season's last two weeks: teams that have clinched, or are out,
# may rest starters, and resting is not on the injury report - so neither the
# pick nor the scorer lists can see it. caveats() adds REST only then; the app
# puts the time the prices were fetched beside it, from the data.
REST_WEEKS = (17, 18)
REST = ("Late season: teams may rest starters, and the model and the scorer lists "
        "cannot see it - resting is not on the injury report.")


def _clean(value):
    """JSON-safe: NaN/inf -> None, numpy scalars -> Python, floats rounded."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else round(f, 6)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%dT%H:%M:%SZ")
    if value is pd.NaT:
        return None
    return value


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write(name, payload, out_dir=APP_DATA):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = _clean(dict(payload, schema=SCHEMA, generated=_now()))
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return path


def pct(x):
    return "—" if x is None or x != x else f"{x * 100:.1f}%"


def caveats(backtest, td=None, props=None, week=None, game_type=None):
    confirm = f"{backtest['periods']['confirm'][0]}-{backtest['periods']['confirm'][1]}"
    blend = backtest["winner"]["blend"][confirm]
    spread = backtest["spread"][confirm]["0"]["hit_rate"]
    total = backtest["total"][confirm]["0"]["hit_rate"]
    out = dict(CAVEATS)
    out["model"] = out["model"].format(acc=pct(blend["accuracy"]), mkt=pct(blend["market_accuracy"]))
    out["lines"] = out["lines"].format(ats=pct(spread), tot=pct(total))
    if backtest["value"]["enabled_at"] is not None:
        out.pop("value_off")
    if game_type == "REG" and week in REST_WEEKS:
        out["rest"] = REST
    if td:
        period = [k for k in td if k[:2] == "20"][-1]
        top = td[period]["top_pick"][td["model"]]
        out["td"] = (
            f"Chance of a rushing or receiving touchdown, if he plays - from his recent carries, "
            f"targets and snaps, his team's expected points from the betting line, how his coach "
            f"shares out touchdowns near the goal line against this defence, the carries and "
            f"targets of teammates listed Out or Doubtful, his last game, and for a player new to "
            f"the league where he was drafted. In {period} "
            f"each team's most likely scorer scored {pct(top['hit_rate'])} of the time "
            f"(the model said {pct(top['mean_prob'])}). Measured, and shown, not applied.")
        groups = td.get("by_usage") or {}
        held = groups.get("held") or {}
        hidden = [k for k, ok in (groups.get("ships") or {}).items() if not ok or k in held]
        dev = "-".join(str(y) for y in (td.get("periods") or {}).get("dev", ("", "")))
        if hidden:
            said = []
            for name in hidden:
                if name in held:     # measured well enough, kept blank for another reason
                    said.append(("no NFL game" if name == "no history" else name) + f": {held[name]}")
                    continue
                # The period where the group missed most is the one that keeps it off.
                measured = [(k, r) for k, r in ((k, (groups.get(k) or {}).get(name)) for k in (dev, period))
                            if r and r.get("ratio") is not None]
                if measured:
                    k, r = max(measured, key=lambda kr: abs(kr[1]["ratio"] - 1))
                    word = "no NFL game" if name == "no history" else f"{name} weighted carries + targets a game"
                    said.append(f"{word}: it said {pct(r['predicted'])} where {pct(r['observed'])} scored ({k})")
            out["td_list"] = (
                "Every active QB, RB, FB, WR and TE is listed - everyone you can back to score. A chance "
                "is shown only where the model was measured as well calibrated: within "
                f"{groups.get('tolerance', 0.2):.0%} of what happened in both {dev} and {period}. "
                "Players with little use or no NFL game are listed with a dash instead"
                + (". For players with " + "; ".join(said) if said else "") + ".")
    out["td_meters"] = TD_METERS_DEFINITION
    out["td_vs_books"] = TD_VS_BOOKS_DEFINITION
    if props:
        period = [k for k in props if k[:2] == "20"][-1]
        parts = []
        for stat, word in (("pass", "passing"), ("rush", "rushing"), ("rec", "receiving")):
            mae = (props[period].get(stat) or {}).get("mae") or {}
            chosen, own = mae.get(props["model"][stat]), mae.get("mean")
            if chosen is not None and own is not None:
                parts.append(f"{word} {chosen:.0f} yards off on average (his own average: {own:.0f})")
        out["props"] = (
            "Projected yards are the middle of what the player's recent usage and his team's "
            "expected points point to - and, for rushing and receiving, the carries and targets "
            f"of teammates listed Out or Doubtful - if he plays. In {period}: " + "; ".join(parts) +
            ". Players went over about half the time, as a middle number should. Shown, not applied.")
    return out


def team_entry(code, state, record, rank, qb_names):
    name, conf, div, _ = nd.TEAMS[code]
    qb = state["last_qb"].get(code)
    off, dfn = state["off_epa"].get(code), state["def_epa"].get(code)
    return {
        "team": code, "name": name, "conference": conf, "division": f"{conf} {div}",
        "elo": state["elo"].get(code), "rank": rank,
        "off_epa": off, "def_epa": dfn,
        # Missing is missing: a team with no measured offence or defence has
        # no net figure, not a made-up 0 or its offence alone.
        "net_epa": None if off is None or dfn is None else off - dfn,
        "points_for": state["points_for"].get(code), "points_against": state["points_against"].get(code),
        "qb": qb_names.get(qb), "qb_rating": state["qb_rating"].get(qb),
        "qb_starts": state["qb_starts"].get(qb),
        "record": record,
    }


def season_range(graded):
    """G1-20: the latest season's graded picks - the chance the pick was
    logged with, and whether it was right - against the range those chances
    expected (shared/expected_range.py), with the replay's NFL line."""
    seasons = [int(p["season"]) for p in graded if p.get("season") is not None]
    if not seasons:
        return expected_range.block([], "this season")
    season = max(seasons)
    return expected_range.block([(p.get("pick_prob"), bool(p["correct"])) for p in graded
                                 if p.get("season") is not None and int(p["season"]) == season],
                                f"in the {season} season", replay=expected_range.replay("NFL"))


def upset_record():
    """week.json's upset_record: how the sides the quick bar's Upsets filter
    shows (+150 or longer, our blend 30% or more) did over past seasons at
    the closing moneyline - the pre-registered experiment's NFL line, read
    through shared/upset_record.py (its shape is there), never typed here."""
    return upsets.record("NFL")


def vs_market(graded):
    """G1-16: the graded picks beside the market's own on the same games
    (shared/market_record.score): each game's outcome is the home side's
    win or loss, our chance the logged home_prob, the market's its logged
    market_prob (cut removed), grouped by week."""
    rows = []
    for p in graded:
        if p.get("home_prob") is None:
            continue
        home_won = (p["pick"] == p["home"]) == bool(p["correct"])
        hp, mp = float(p["home_prob"]), p.get("market_prob")
        rows.append({"ours": {"home": hp, "away": 1 - hp}, "ours_pick": "home" if p["pick"] == p["home"] else "away",
                     "market": None if mp is None else {"home": float(mp), "away": 1 - float(mp)},
                     "outcome": "home" if home_won else "away", "group": f"{p['season']}-{int(p['week']):02d}"})
    return market_record.score(rows)


# F1-16: each input's last good fetch and how old it may be before the app
# says so (when a game starts within two days). The books' lines: the age at
# which market_for drops them; the TD prices: the window they are bought in.
NFLVERSE_LIMIT_H = 30
NEWS_LIMIT_H = 24


def sources(cache, news):
    """[{name, at, limit_h, why}] for week.json (F1-16)."""
    def newest(fetches, ok):
        t = [f["at"] for f in fetches or [] if f.get("status") == 200 and ok(f)]
        return max(t) if t else None

    def src(name, at, limit_h, why):
        return {"name": name, "at": at, "limit_h": limit_h, "why": None if at else why}
    fetches = cache.get("fetches")
    return [
        src("The books' lines", newest(fetches, lambda f: not f.get("market")), no.STALE_AFTER_DAYS * 24,
            "none bought yet"),
        src("Touchdown prices", newest(fetches, lambda f: f.get("market") == no.TD_MARKET), no.TD_WINDOW_HOURS,
            "none bought yet"),
        src("Schedule, scores and injuries (nflverse)", (cache.get("synced") or {}).get("nflverse"),
            NFLVERSE_LIMIT_H, "no sync noted yet"),
        src("News (RotoWire)", newest((news or {}).get("fetches"), lambda f: True), NEWS_LIMIT_H, "none read yet"),
    ]


# F1-02 ships the final price refresh after the inactives: picks whose
# games kick off from here on are the "after" side of its check.
FINAL_REFRESH_SINCE = "2026-12-23"


def qb_check(picks, games):
    """F1-14: how often the quarterback a pick was last logged with before
    kickoff was not the one who started (nflverse's starter once the game
    is played), per team-game - and which. A team-game whose logged QB has
    no id is counted apart, never as right or wrong."""
    if games is None or not len(games):
        return None
    started = {}
    for g in games[games["played"]].itertuples(index=False):
        started[(g.game_id, "home")] = (g.home_qb_id, g.home_qb)
        started[(g.game_id, "away")] = (g.away_qb_id, g.away_qb)
    checked, wrong, unknown = 0, [], 0
    for p in picks:
        for side in ("home", "away"):
            s = started.get((p.get("game_id"), side))
            if s is None or not isinstance(s[0], str):
                continue
            q = p.get(f"{side}_qb") or {}
            if not q.get("id"):
                unknown += 1
                continue
            checked += 1
            if q["id"] != s[0]:
                wrong.append({"game_id": p["game_id"], "team": p.get(side), "logged": q.get("name"),
                              "started": s[1], "source": q.get("source"),
                              # None: logged before the dated list was kept (F1-14).
                              "qb_entries": len(p["qb_log"]) if p.get("qb_log") else None})
    return {"team_games": checked, "wrong": len(wrong), "share": len(wrong) / checked if checked else None,
            "no_logged_id": unknown, "games": wrong}


def close_gap(graded, games):
    """F1-02's check: how far each graded pick's logged market price (home
    side, cut removed) sat from nflverse's closing moneyline (cut removed),
    its final logged price and its first, as medians - before and after the
    final refresh shipped. F1-02's target, read after 4 game weeks: the
    final price's median gap 0.004 or less."""
    if games is None or not len(games):
        return {"reason": "no schedule on file"}
    close = {}
    for g in games.itertuples(index=False):
        h, a = getattr(g, "home_ml", None), getattr(g, "away_ml", None)
        if h is not None and a is not None and pd.notna(h) and pd.notna(a):
            close[g.game_id] = no._no_vig(h, a)
    sides = {"before": {"final": [], "first": []}, "after": {"final": [], "first": []}}
    for p in graded:
        c = close.get(p.get("game_id"))
        if c is None or p.get("market_prob") is None:
            continue
        side = sides["after" if str(p.get("kickoff", ""))[:10] >= FINAL_REFRESH_SINCE else "before"]
        side["final"].append(abs(float(p["market_prob"]) - c))
        first = (p.get("first") or {}).get("market_prob")
        if first is not None:
            side["first"].append(abs(float(first) - c))

    def med(x):
        return None if not x else float(np.median(x))
    return {"since": FINAL_REFRESH_SINCE, "target": 0.004,
            **{k: {"games": len(v["final"]), "final": med(v["final"]), "first_games": len(v["first"]),
                   "first": med(v["first"])} for k, v in sides.items()},
            "note": "the median gap between the logged market price and the closing price, both with the cut "
                    "removed; the target applies after 4 game weeks"}


def track_record(log, games=None):
    """The live record of picks logged before kickoff, graded."""
    picks = list(log.get("picks", {}).values())
    graded = [p for p in picks if p.get("correct") is not None]
    ats = [p for p in picks if p.get("spread_correct") is not None]
    tot = [p for p in picks if p.get("total_correct") is not None]
    seasons = {}
    for p in graded:
        s = seasons.setdefault(int(p["season"]), {"season": int(p["season"]), "picks": 0, "correct": 0})
        s["picks"] += 1
        s["correct"] += int(bool(p["correct"]))
    weeks = {}
    for p in graded:
        key = (int(p["season"]), int(p["week"]))
        w = weeks.setdefault(key, {"season": key[0], "week": key[1], "picks": 0, "correct": 0})
        w["picks"] += 1
        w["correct"] += int(bool(p["correct"]))
    ll = [-(math.log(p["pick_prob"]) if p["correct"] else math.log(1 - p["pick_prob"]))
          for p in graded if p.get("pick_prob") and 0 < p["pick_prob"] < 1]
    return {
        "logged": len(picks),
        "graded": len(graded),
        "correct": sum(1 for p in graded if p["correct"]),
        "accuracy": (sum(1 for p in graded if p["correct"]) / len(graded)) if graded else None,
        "log_loss": (sum(ll) / len(ll)) if ll else None,
        "pending": sum(1 for p in picks if p.get("correct") is None and not p.get("void")),
        "ats": {"picks": len(ats), "correct": sum(1 for p in ats if p["spread_correct"])},
        "yards": {"picks": sum(1 for p in picks for side in ("home_leaders", "away_leaders")
                               for l in (p.get(side) or {}).values() if l.get("over") is not None),
                  "over": sum(1 for p in picks for side in ("home_leaders", "away_leaders")
                              for l in (p.get(side) or {}).values() if l.get("over"))},
        "td": {"picks": sum(1 for p in picks for side in ("home_td", "away_td") for t in (p.get(side) or [])
                            if t.get("scored") is not None),
               "scored": sum(1 for p in picks for side in ("home_td", "away_td") for t in (p.get(side) or [])
                             if t.get("scored"))},
        "totals": {"picks": len(tot), "correct": sum(1 for p in tot if p["total_correct"])},
        "by_season": sorted(seasons.values(), key=lambda r: r["season"]),
        "by_week": sorted(weeks.values(), key=lambda r: (r["season"], r["week"])),
        "basis": "one pick per game, the last one logged before kickoff",
        "vs_market": vs_market(graded),
        "close_gap": close_gap(graded, games),
        "qb_check": qb_check(picks, games),
        # G1-05: the closing price beside each graded pick - coverage only.
        "close_record": nfl_close.record(log),
        # G1-20: this season's count right against the range its chances expected.
        "expected_range": season_range(graded),
    }


# ------------------------------------------------------------ history (N2-01)

TEAM_SPLIT = nd.NFL / "engine" / "experiments" / "team_split_test.json"
SPLIT_KINDS = (("total", "totals"), ("winner", "winners"), ("spread", "the spread"))
CARD_KEYS = ("game_id", "kickoff", "away", "home", "game_type", "pick", "pick_prob", "tier",
             "market_spread", "market_total", "model_spread", "model_total", "final", "correct",
             "spread_correct", "total_correct", "spread_pick", "total_pick", "model_prob", "market_prob")


def market_side(p):
    """The market's own pick as logged before kickoff: the side its no-vig
    chance (market_prob, the home team's) favoured, that chance, and - once
    final - whether that side won (None on a tie, a coin-flip price or no
    price). The owner's comparison of our picks with the market's."""
    mp = p.get("market_prob")
    if mp is None or mp == 0.5:
        return {"market_pick": None, "market_pick_prob": None, "market_correct": None}
    side = "home" if mp > 0.5 else "away"
    f = p.get("final") or {}
    won = None
    if f.get("home") is not None and f.get("away") is not None and f["home"] != f["away"]:
        won = (f["home"] > f["away"]) == (side == "home")
    return {"market_pick": p.get(side), "market_pick_prob": mp if side == "home" else 1 - mp, "market_correct": won}


def model_side(p):
    """The model alone's pick (model_prob, the home team's chance before the
    market blend) and, once final, whether it won (None on a tie or 0.5)."""
    mp = p.get("model_prob")
    if mp is None or mp == 0.5:
        return {"model_pick": None, "model_correct": None}
    side = "home" if mp > 0.5 else "away"
    f = p.get("final") or {}
    won = None
    if f.get("home") is not None and f.get("away") is not None and f["home"] != f["away"]:
        won = (f["home"] > f["away"]) == (side == "home")
    return {"model_pick": p.get(side), "model_correct": won}


def score_off(p):
    """How far the model's score was from the final, in points: the total
    and the home margin. None until final or without the model's score."""
    f = p.get("final") or {}
    if p.get("model_total") is None or p.get("model_spread") is None or f.get("home") is None or f.get("away") is None:
        return None
    return {"total": abs(p["model_total"] - (f["home"] + f["away"])),
            "margin": abs(p["model_spread"] - (f["home"] - f["away"]))}


def model_score(spread, total):
    """The model's score: its home margin and total read as two scores.
    None when either is missing."""
    if spread is None or total is None:
        return None
    return {"home": (total + spread) / 2.0, "away": (total - spread) / 2.0}


def past_cards(log):
    """Every week of the pick log as the card the app showed: the pick, the
    model's score, the final and how each call went - newest week first."""
    weeks = {}
    for p in log.get("picks", {}).values():
        if p.get("void") or p.get("season") is None or p.get("week") is None:
            continue
        key = (int(p["season"]), int(p["week"]), p.get("game_type") or "REG")
        w = weeks.setdefault(key, {"season": key[0], "week": key[1], "game_type": key[2], "games": []})
        card = {k: p.get(k) for k in CARD_KEYS}
        card["model_score"] = model_score(p.get("model_spread"), p.get("model_total"))
        card.update(market_side(p))
        card.update(model_side(p))
        card["score_off"] = score_off(p)
        w["games"].append(card)
    out = []
    for key in sorted(weeks, reverse=True):
        w = weeks[key]
        w["games"].sort(key=lambda g: (str(g.get("kickoff") or ""), g["game_id"]))
        for kind, field in (("winner", "correct"), ("total", "total_correct"), ("spread", "spread_correct"),
                            ("market_winner", "market_correct")):
            done = [g for g in w["games"] if g.get(field) is not None]
            w[kind] = [sum(1 for g in done if g[field]), len(done)]
        # Our pick against the market's favourite: how often they were the
        # same side; and where the model alone and the market differed, who
        # was right.
        both = [g for g in w["games"] if g.get("pick") and g.get("market_pick")]
        w["same_as_market"] = [sum(1 for g in both if g["pick"] == g["market_pick"]), len(both)]
        split_games = [g for g in w["games"] if g.get("model_pick") and g.get("market_pick") and g["model_pick"] != g["market_pick"]]
        graded = [g for g in split_games if g.get("model_correct") is not None and g.get("market_correct") is not None]
        w["model_vs_market"] = {"games": len(split_games), "graded": len(graded),
                                "model_right": sum(1 for g in graded if g["model_correct"]),
                                "market_right": sum(1 for g in graded if g["market_correct"])}
        off = [g["score_off"] for g in w["games"] if g.get("score_off")]
        w["score_off"] = ({"games": len(off), "total": sum(o["total"] for o in off) / len(off),
                           "margin": sum(o["margin"] for o in off) / len(off)} if off else None)
        out.append(w)
    return out


def team_records(log, split=None):
    """Per team (the franchise's current code): the live record of the
    picks logged before kickoff in its games - winners, the model's side
    of the total and of the spread, and how its games finished against the
    total as logged - and, from the registered N2-01 file, the 2016-2025
    walk-forward backtest's record on the same three."""
    teams = {}

    def rec(code):
        code = nd.FRANCHISE.get(code, code)
        return teams.setdefault(code, {"live": {"winner": [0, 0], "total": [0, 0], "spread": [0, 0],
                                                "market_winner": [0, 0], "over_under_push": [0, 0, 0]}})
    for p in log.get("picks", {}).values():
        if p.get("void") or not p.get("final"):
            continue
        for side in ("home", "away"):
            live = rec(p[side])["live"]
            for kind, field in (("winner", "correct"), ("total", "total_correct"), ("spread", "spread_correct")):
                if p.get(field) is not None:
                    live[kind][0] += int(bool(p[field]))
                    live[kind][1] += 1
            # The market's favourite in the same games, beside our winner picks.
            mc = market_side(p)["market_correct"]
            if mc is not None:
                live["market_winner"][0] += int(mc)
                live["market_winner"][1] += 1
            line, f = p.get("market_total"), p["final"]
            if line is not None and f.get("home") is not None and f.get("away") is not None:
                total = f["home"] + f["away"]
                live["over_under_push"][0 if total > line else 1 if total < line else 2] += 1
    for kind, _ in SPLIT_KINDS:
        for code, halves in (((split or {}).get("kinds", {}).get(kind) or {}).get("by_team") or {}).items():
            back = rec(code).setdefault("backtest", {})
            back[kind] = [halves["A"][0] + halves["B"][0], halves["A"][1] + halves["B"][1]]
    return teams


def split_sentence(split):
    """N2-01's sentence, built from its result file's words and numbers."""
    kinds = (split or {}).get("kinds") or {}
    if not all(k in kinds for k, _ in SPLIT_KINDS):
        return None
    (a0, a1), (b0, b1) = split["halves"]["A"], split["halves"]["B"]
    rep = [name for k, name in SPLIT_KINDS if kinds[k]["word"] == "repeated"]
    nope = [name for k, name in SPLIT_KINDS if kinds[k]["word"] != "repeated"]
    join = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " or " + xs[-1]
    nums = "; ".join(f"{name} r {kinds[k]['r']:+.2f}, interval {kinds[k]['lo']:+.2f} to {kinds[k]['hi']:+.2f}"
                     for k, name in SPLIT_KINDS)
    if not rep:
        head = (f"A team's record in {a0}-{a1} did not predict its record in {b0}-{b1} on {join(nope)} "
                f"({nums}; registered test N2-01). Read a team's record here as history, not as a reason "
                "to back its games.")
    else:
        head = (f"A team's record in {a0}-{a1} predicted its record in {b0}-{b1} on {join(rep)}"
                + (f", not on {join(nope)}" if nope else "")
                + f" ({nums}; registered test N2-01). A split that repeats is still no edge over the price on its own.")
    return head


def score_miss(log):
    """How far the model's score was from the final in the live log: the
    total and the margin, beside the market's lines as logged."""
    rows = [p for p in log.get("picks", {}).values()
            if not p.get("void") and p.get("final") and p.get("model_total") is not None
            and p.get("model_spread") is not None]
    if not rows:
        return {"games": 0, "missing_reason": "no graded game with the model's score yet"}
    tot = [p["final"]["home"] + p["final"]["away"] for p in rows]
    mar = [p["final"]["home"] - p["final"]["away"] for p in rows]
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    mk = [(t, p["market_total"]) for t, p in zip(tot, rows) if p.get("market_total") is not None]
    ms = [(m, p["market_spread"]) for m, p in zip(mar, rows) if p.get("market_spread") is not None]
    return {"games": len(rows),
            "model_total": mean([abs(p["model_total"] - t) for p, t in zip(rows, tot)]),
            "model_margin": mean([abs(p["model_spread"] - m) for p, m in zip(rows, mar)]),
            "market_total": mean([abs(line - t) for t, line in mk]), "market_total_games": len(mk),
            "market_margin": mean([abs(line - m) for m, line in ms]), "market_margin_games": len(ms)}


def history_payload(log, split_path=TEAM_SPLIT, archive_dir=None):
    """history.json: past cards, per-team records and the score miss. A
    week whose full cards are archived (nfl_archive.py) names its file."""
    path = Path(split_path)
    split = json.loads(path.read_text()) if path.exists() else None
    # The seasons the per-team backtest covers: the test's two halves.
    years = ([split["halves"]["A"][0], split["halves"]["B"][1]]
             if split and split.get("halves") else None)
    weeks = past_cards(log)
    files = ({p.stem: f"weeks/{p.name}" for p in Path(archive_dir).glob("*-*-*.json")}
             if archive_dir is not None and Path(archive_dir).exists() else {})
    for w in weeks:
        f = files.get(f"{w['season']}-{w['game_type']}-{int(w['week']):02d}")
        if f:
            w["archive"] = f
    return {"weeks": weeks, "teams": team_records(log, split), "backtest_years": years,
            "split": ({"sentence": split_sentence(split), "registered_at": split.get("plan_registered_at"),
                       "halves": split.get("halves"),
                       "kinds": {k: {x: split["kinds"][k][x] for x in ("word", "r", "lo", "hi")}
                                 for k, _ in SPLIT_KINDS}}
                      if split else {"missing_reason": "the per-team test (N2-01) has no result file"}),
            "score_miss": score_miss(log),
            "basis": "picks logged before kickoff (prediction_history.json); the backtest is "
                     + (f"the {years[0]}-{years[1]} walk-forward the Record tab reports" if years
                        else "the walk-forward the Record tab reports")}


# ------------------------------------------------------------ touchdown meters

TD_METERS_DEFINITION = (
    "Two meters from the live record - touchdown picks logged before kickoff, games graded "
    "from the box score. TOP 3 -> SCORED: of the times a player was in his team's top three "
    "most likely touchdown scorers, how often he scored a rushing or receiving touchdown; a "
    "pick who did not play is left out, as every chance was if he plays. NOT TOP 3 -> NO TD: "
    "of the times a player played without being in that top three, how often he did not "
    "score. Where the whole list a bettor could back (every active QB, RB, FB, WR and TE) was "
    "logged before kickoff, 'not top 3' is the rest of that list who played. Games logged "
    "before that list was, with only the top three, rebuild 'not top 3' from the snap counts: "
    "every other player of the team who took an offensive snap at QB, RB, FB, WR or TE, his "
    "touchdowns from the box score (none if he has no box-score line).")


def _meter(n, hits, key):
    return {"n": n, key: hits, "rate": hits / n if n else None}


def _blank():
    return {"top3": [0, 0], "rest": [0, 0]}


def _meters(acc):
    return {"top3": _meter(*acc["top3"], "scored"), "rest": _meter(*acc["rest"], "no_td")}


def td_meters(log, lines):
    """For every player and team, and overall: how the touchdown picks did.

    top3 - each time a player was in his team's logged top three and played:
      n, scored (he scored a rushing or receiving TD), rate.
    rest - each time a player played without being in it: n, no_td (he did
      not score), rate. A game whose whole list was logged before kickoff
      (home_td_all / away_td_all) counts the rest of that list who played,
      once it is graded (td_all_graded); an older game, with only the top
      three logged, counts every other player of the team who took an
      offensive snap at QB, RB, FB, WR or TE (`lines`, from
      nfl_predict.td_record_lines), with his touchdowns from the box score.
      A side whose snap counts are not in yet is pending, not counted.

    Only games whose top three are graded (td_graded) count, and only sides
    with touchdown picks logged: nothing here was decided after kickoff but
    who played and who scored. Returns overall, by_week, teams, players,
    pending (sides waiting for snap counts) and the definition. A player's
    team is his latest; one counted for more than one team also carries
    by_team (_split())."""
    snapped = lines[lines["in_snaps"].astype(bool)] if len(lines) else lines
    by_side = {key: g for key, g in snapped.groupby(["game_id", "team"])} if len(snapped) else {}
    events, pending = [], 0
    picks = sorted(log.get("picks", {}).items(), key=lambda kv: (str(kv[1].get("kickoff")), kv[0]))
    for gid, p in picks:
        if not p.get("td_graded"):
            continue
        for side in ("home", "away"):
            top = p.get(f"{side}_td") or []
            if not top:
                continue
            team = p.get(side)
            base = {"season": int(p["season"]), "week": int(p["week"]), "team": team}
            for t in top:
                if t.get("scored") is None:       # did not play: not a miss
                    continue
                events.append(dict(base, gsis_id=t.get("gsis_id"), name=t.get("name"),
                                   position=t.get("position"), kind="top3", hit=bool(t["scored"])))
            top_ids = {t.get("gsis_id") for t in top}
            top_names = {t.get("name") for t in top}
            full = p.get(f"{side}_td_all")
            if full is not None:
                if not p.get("td_all_graded"):
                    pending += 1
                    continue
                rest = [(t.get("gsis_id"), t.get("name"), t.get("position"), not t["scored"])
                        for t in full if t.get("gsis_id") not in top_ids and t.get("scored") is not None]
                source = "list"
            else:
                g = by_side.get((gid, team))
                if g is None:
                    pending += 1
                    continue
                rest = [(i, n, pos, not (tds >= 1)) for i, n, pos, tds in
                        zip(g["gsis_id"], g["name"], g["position"], g["tds"].astype(float))
                        if i not in top_ids and n not in top_names]
                source = "snaps"
            for gsis, name, pos, no_td in rest:
                events.append(dict(base, gsis_id=gsis, name=name, position=pos, kind="rest", hit=no_td,
                                   source=source))

    overall, weeks, teams, players = _blank(), {}, {}, {}
    sources = {}
    for e in events:
        accs = [overall, weeks.setdefault((e["season"], e["week"]), _blank()),
                teams.setdefault(e["team"], _blank())]
        if e["gsis_id"]:
            pl = players.setdefault(e["gsis_id"], dict(_blank(), info={}, by_team={}))
            pl["info"] = {"name": e["name"], "team": e["team"], "position": e["position"]}   # latest wins
            accs += [pl, pl["by_team"].setdefault(e["team"], _blank())]
        for acc in accs:
            acc[e["kind"]][0] += 1
            acc[e["kind"]][1] += int(e["hit"])
        if e["kind"] == "rest":
            sources.setdefault((e["season"], e["week"]), set()).add(e["source"])
    return {
        "overall": _meters(overall),
        "by_week": [dict(_meters(acc), season=s, week=w, rest_from=sorted(sources.get((s, w), ())))
                    for (s, w), acc in sorted(weeks.items())],
        "teams": sorted(({"team": code, "name": nd.TEAMS.get(code, (code,))[0], **_meters(acc)}
                         for code, acc in teams.items()),
                        key=lambda t: (-(t["top3"]["n"] + t["rest"]["n"]), t["team"])),
        "players": sorted(({"gsis_id": gsis, **acc["info"], **_meters(acc), **_split(acc["by_team"])}
                           for gsis, acc in players.items()),
                          key=lambda r: (str(r["team"]), -r["top3"]["n"], -r["rest"]["n"], str(r["name"]))),
        "pending": pending,
        "list_from": min((k for k, v in sources.items() if "list" in v), default=None),
        "definition": TD_METERS_DEFINITION,
    }


# -------------------------------------------------- touchdown picks vs the books

TD_VS_BOOKS_DRAWS = 2000
TD_VS_BOOKS_SEED = 0
TD_VS_BOOKS_GROUPS = ("top3", "all", "above_book")
TD_VS_BOOKS_DEFINITION = (
    "Our touchdown chance against the books' anytime-TD price, both logged before kickoff and "
    "graded from the box score. Counted: a listed player with a chance and a price seen before "
    "kickoff, who played (a bet on a player who does not play is void). Our top 3 is each team's "
    "three most likely scorers; every priced player is the whole list with a chance; above the "
    "books' is where our chance was higher than the chance the price implies. 'Books said' is 1 / "
    "the consensus price, the books' margin left in, so it reads above the books' fair chance. "
    "Return is the profit per 1 staked on every such pick at the consensus price (est.: a "
    "bettor's own book pays its own price), with a 95% interval from resampling whole games. "
    "A return below 0% lost money; an interval that crosses 0% has not shown either way.")


def _priced_td(t, kickoff):
    """(our chance, the books' implied chance, decimal price, scored) for a
    logged TD pick that counts, else None: a chance, a price seen before
    kickoff, and played."""
    price = t.get("price") or {}
    dec, implied, seen = price.get("decimal"), price.get("implied"), price.get("as_of")
    if t.get("prob") is None or t.get("scored") is None or implied is None or not dec or dec <= 1:
        return None
    try:
        if not seen or pd.Timestamp(seen) >= kickoff:
            return None
    except (TypeError, ValueError):
        return None
    return float(t["prob"]), float(implied), float(dec), bool(t["scored"])


def td_vs_books_rows(log):
    """One row per counted pick: game_id, season, week, top3, prob,
    implied, decimal, scored. Only graded games; a side's whole list when
    it was logged and graded, else its top three."""
    rows = []
    for gid, p in sorted((log.get("picks") or {}).items()):
        if not p.get("td_graded") or not p.get("kickoff"):
            continue
        kickoff = pd.Timestamp(p["kickoff"])
        for side in ("home", "away"):
            top = p.get(f"{side}_td") or []
            top_ids = {t.get("gsis_id") for t in top}
            full = p.get(f"{side}_td_all") if p.get("td_all_graded") else None
            for t in (full if full is not None else top):
                got = _priced_td(t, kickoff)
                if got:
                    rows.append({"game_id": gid, "season": int(p["season"]), "week": int(p["week"]),
                                 "top3": t.get("gsis_id") in top_ids, "prob": got[0],
                                 "implied": got[1], "decimal": got[2], "scored": got[3]})
    return pd.DataFrame(rows, columns=["game_id", "season", "week", "top3", "prob", "implied",
                                       "decimal", "scored"])


def _vs_books(rows, draws, seed):
    n = len(rows)
    if not n:
        return {"n": 0, "games": 0}
    y = rows["scored"].to_numpy(float)
    prob, implied, dec = (rows[c].to_numpy(float) for c in ("prob", "implied", "decimal"))
    profit = y * dec - 1.0
    out = {"n": int(n), "games": int(rows["game_id"].nunique()), "scored": int(y.sum()),
           "rate": float(y.mean()), "ours": float(prob.mean()), "books": float(implied.mean()),
           "brier_ours": float(((prob - y) ** 2).mean()),
           "brier_books": float(((implied - y) ** 2).mean()),
           "roi": float(profit.mean()), "roi_low": None, "roi_high": None}
    by_game = pd.DataFrame({"g": rows["game_id"].to_numpy(), "p": profit}).groupby("g")["p"]
    sums, counts = by_game.sum().to_numpy(), by_game.count().to_numpy()
    if len(sums) >= 2:
        rng = np.random.default_rng(seed)
        pick = rng.integers(0, len(sums), size=(draws, len(sums)))
        roi = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
        out["roi_low"], out["roi_high"] = (float(v) for v in np.percentile(roi, [2.5, 97.5]))
    return out


def td_vs_books(log, draws=TD_VS_BOOKS_DRAWS, seed=TD_VS_BOOKS_SEED):
    """Our touchdown picks against the books' anytime-TD price, from the
    live log (TD_VS_BOOKS_DEFINITION): for our top 3, every priced player,
    and those our chance put above the books', how often they scored, what
    we said, what the price said, and the flat-stake return with its
    interval. Weeks are listed so a small sample reads as one."""
    rows = td_vs_books_rows(log)
    groups = {"top3": rows[rows["top3"]], "all": rows,
              "above_book": rows[rows["prob"] > rows["implied"]]}
    weeks = sorted({(int(s), int(w)) for s, w in zip(rows["season"], rows["week"])})
    return {"groups": {k: _vs_books(g, draws, seed) for k, g in groups.items()},
            "weeks": [{"season": s, "week": w} for s, w in weeks],
            "definition": TD_VS_BOOKS_DEFINITION}


def _split(by_team):
    """A player counted for more than one team (traded, or signed from
    another) carries by_team: {team: his two meters for that team}, so a
    team's players add up to the team's meters; one team, nothing extra."""
    if len(by_team) < 2:
        return {}
    return {"by_team": {team: _meters(acc) for team, acc in sorted(by_team.items())}}


def _no_meters():
    return {"top3": _meter(0, 0, "scored"), "rest": _meter(0, 0, "no_td")}


def team_td_meters(meters, team):
    """One team's two meters; n = 0 and rate None when it has none yet."""
    for t in (meters or {}).get("teams", []):
        if t["team"] == team:
            return {"top3": t["top3"], "rest": t["rest"]}
    return _no_meters()


def attach_td_meters(game, meters):
    """Each listed touchdown player's two meters, and each side's team
    meters, on a week.json game. Copies the lists: a logged list stays as
    it was logged."""
    by_id = {p["gsis_id"]: {"top3": p["top3"], "rest": p["rest"]} for p in (meters or {}).get("players", [])}
    for key in ("home_td", "away_td", "home_td_all", "away_td_all"):
        if game.get(key):
            game[key] = [dict(e, meters=by_id.get(e.get("gsis_id")) or _no_meters()) for e in game[key]]
    game["td_meters"] = {side: team_td_meters(meters, game[side]) for side in ("home", "away")}
    return game


# ---------------------------------------------------------------- same-game tickets

def load_sgp_history(path=SGP_HISTORY):
    """A same-game tickets' backtest payload (v1's by default, v2's at
    SGP2_HISTORY), or None when none is on file."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


# What week.json's sgp.history keeps of the backtest's payload.
SGP_HISTORY_KEYS = ("generated", "through", "history_from", "current_season", "periods", "games",
                    "left_out", "roi_reason", "td_prices", "td_groups", "inputs", "kinds")
# ...and of v2's, which also carries its choice and what it reports beside it:
# the confident games per period, the chosen pair and the objective that
# chose it, every pair of the grid, SMALL with the game's best TD, and v1 on
# the same games (all of it report-only but the choice).
SGP2_HISTORY_KEYS = SGP_HISTORY_KEYS + ("confident_games", "chosen", "grid", "alt_small", "v1_same_games",
                                         "overlap")

# v1, retired: said beside its meters.
SGP_V1_RETIRED = (f"{sgp.VERSION} is retired: each game's tickets are built by {sgp2.VERSION} now. The "
                  f"{sgp.VERSION} tickets logged before kickoff stay logged and are graded by its own rules, "
                  "and its history and live meters are kept here, measured as before.")


def _sgp_history(payload, rule=sgp, keys=SGP_HISTORY_KEYS, script="experiments/nfl_sgp_backtest.py"):
    """The backtest's meters as the app shows them, or why there are none:
    no file, or one built by another version of the rule."""
    if payload is None:
        return {"available": False,
                "reason": f"no same-game ticket backtest on file ({script})"}
    if payload.get("version") != rule.VERSION:
        return {"available": False,
                "reason": f"the backtest on file is {payload.get('version')}, the rule is {rule.VERSION}"}
    return dict({k: payload.get(k) for k in keys}, available=True, reason=None)


def _sgp2_history(payload):
    """v2's history, or why there is none - also when the pair it replayed
    is not the one the rule holds (a file written before --choose)."""
    out = _sgp_history(payload, sgp2, SGP2_HISTORY_KEYS, "experiments/nfl_sgp2_backtest.py")
    if not out["available"]:
        return out
    if sgp2.CONFIDENT is None or sgp2.TD_FLOOR is None:
        return {"available": False, "reason": sgp2.NOT_CHOSEN}
    chosen = payload.get("chosen") or {}
    if (chosen.get("confident"), chosen.get("td_floor")) != (sgp2.CONFIDENT, sgp2.TD_FLOOR):
        return {"available": False,
                "reason": (f"the backtest on file replayed CONFIDENT {chosen.get('confident')} and TD_FLOOR "
                           f"{chosen.get('td_floor')}; the rule holds {sgp2.CONFIDENT} and {sgp2.TD_FLOOR}")}
    return out


def _live(log, rule):
    """(the logged games, the live meters) of one version: every ticket of
    `rule.VERSION` logged before kickoff (prediction_history.json), graded
    or pending, metered by that version's summarise."""
    logged = [p for p in (log.get("picks") or {}).values()
              if any(t.get("version") == rule.VERSION for t in p.get("tickets") or [])]
    tickets = [t for p in logged for t in p["tickets"] if t.get("version") == rule.VERSION]
    kinds = rule.summarise(tickets)
    # G1-20: each kind's season-to-date count of tickets that landed against
    # the range the product chances (of the legs that stood) expected.
    season = max((int(p["season"]) for p in logged if p.get("season") is not None), default=None)
    for kind, m in kinds.items():
        decided = [t for p in logged if p.get("season") is not None and int(p["season"]) == season
                   for t in p["tickets"] if t.get("version") == rule.VERSION and t.get("kind") == kind
                   and t.get("built") and t.get("result") in (sgp.WON, sgp.LOST) and t.get("chance_graded") is not None]
        m["expected_range"] = expected_range.block([(t["chance_graded"], t["result"] == sgp.WON) for t in decided],
                                                   f"in the {season} season" if season else "this season")
    return logged, {"games": len(logged), "graded_games": sum(bool(p.get("tickets_graded")) for p in logged),
                    "first_kickoff": min((p["kickoff"] for p in logged), default=None),
                    "kinds": kinds}


def _v1_caveats():
    """v1's sentences (nfl_sgp), one wording live and history."""
    return {
        "edge": sgp.NO_EDGE, "chance": sgp.CHANCE_NOTE, "est": sgp.EST_PAYOUT,
        "est_erratum": sgp.EST_ERRATUM, "roi_priced": sgp.ROI_PRICED, "prices": sgp.PRICE_NOTE, "exact": sgp.EXACT_PAYOUT, "bias": sgp.KNOWN_BIAS,
        "meters": sgp.METER_NOTE, "live": sgp.LIVE_ROI, "slots": sgp.SLOT_RULE,
        "rookie": sgp.ROOKIE_RULE, "not_in_v1": sgp.NOT_IN_V1,
        "legs": dict(sgp.LEG_RULES), "tickets": dict(sgp.TICKET_RULES)}


def sgp_v1_block(log, history=None):
    """v1's (sgp-v1, retired) meters, history and live, and the rule's words
    beside them - week.json's "sgp" before v2, under sgp.v1 now, labelled
    retired (SGP_V1_RETIRED).

      history  the backtest's (nfl/data/sgp_backtest.json, `history`): per
               kind, per period, its meters and chance bins, when it was
               generated and the last game it replayed
      live     nfl_sgp.summarise of every ticket of this rule's version logged
               before kickoff (prediction_history.json), graded or pending -
               return at the logged est. payout (an estimate, not a bound:
               est_erratum)
      caveats  the rule's own sentences (nfl_sgp): no edge claimed, the
               product chance, est. prices and the exact payout, the
               backtest's known bias, the meters, what v1 leaves out - and
               est_erratum, the correction found after the rule was fixed,
               shown beside v1's words on the est. payout and live return
    """
    return {
        "version": sgp.VERSION, "rule": "nfl/engine/nfl_sgp.py", "retired": True,
        "retired_note": SGP_V1_RETIRED, "kinds": list(sgp.KINDS),
        "legs": dict(sgp.LEGS), "stake": sgp.STAKE_UNIT, "use_cap": sgp.USE_CAP,
        "rookie_floor": sgp.ROOKIE_FLOOR,
        "history": _sgp_history(history),
        "live": _live(log, sgp)[1],
        "caveats": _v1_caveats(),
    }


PRICE_DRIFT = nd.NFL / "engine" / "experiments" / "price_drift_test.py"
SGP3_TEST = nd.NFL / "engine" / "experiments" / "sgp3_medium_test.py"


def price_timing():
    """C1-11: when to place the bet - the pre-registered drift check's
    verdict and its sentence once it has run (experiments/price_drift_test.
    json), else how many games are ready of the 250 it needs. Never a drift
    computed outside that test; a failure to read it says why."""
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("price_drift_test", PRICE_DRIFT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.status()
    except Exception as e:      # the panel says why, never a number dressed as one
        return {"state": "missing", "rows": None, "needed": None,
                "text": f"When to place the bet: the check could not be read ({type(e).__name__})."}


def sgp3_block(replay=None, result=None):
    """C1-02: v3's MEDIUM shown beside v2's until its pre-registered quote
    test decides - the replay's bar, the pairs the decision needs and the
    words, all from experiments/sgp3_medium_replay.json and the test's own
    constants; `show` False once the decision is on file."""
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("sgp3_medium_test", SGP3_TEST)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        replay, result = Path(replay or mod.REPLAY_OUT), Path(result or mod.OUT)
        if not replay.exists():
            return {"show": False, "reason": "the v3 replay has not run (experiments/sgp3_medium_test.py)"}
        r = json.loads(replay.read_text())
        bar, h = r["ratio"]["bar"], r["ratio"]
        decided = json.loads(result.read_text())["verdict"] if result.exists() else None
    except Exception as e:      # never a number dressed as one
        return {"show": False, "reason": f"the v3 test could not be read ({type(e).__name__})"}
    if decided is not None:
        words = ("The paired-quote test passed: v3's MEDIUM is to replace v2's." if decided["v3_replaces_medium"]
                 else "The paired-quote test did not pass: v2's MEDIUM stays and the v3 slip is no longer shown.")
    else:
        words = (f"Where v3's MEDIUM (the pick's-team scorer and, unless the UNDER is clearly likelier, the OVER) "
                 f"differs from v2's, its slip is shown under v2's with its own odds box - not a ticket yet. Type "
                 f"Stake's quote for both before kickoff: once {mod.MIN_PAIRS} games have both, a test written down "
                 f"before any quote was typed decides once. v3 replaces MEDIUM only if, at the median, its quote is "
                 f"more than {bar:.3f} of v2's: in the {mod.SEASONS[0]}-{mod.SEASONS[1]} replay v3's slip hit "
                 f"{h['hit_v3']:.1%} against v2's {h['hit_v2']:.1%} on the {h['games']:,} games where they differ, "
                 "and the bar allows for that replay's uncertainty.")
    return {"show": decided is None, "version": sgp3.VERSION, "min_pairs": mod.MIN_PAIRS, "bar": bar,
            "decided": decided, "text": words, "reason": None}


def sgp_block(log, history=None, v1_history=None):
    """week.json's "sgp": v2's (sgp-v2, nfl_sgp2) ticket meters, history and
    live, the pair it was chosen with and the grid, and its rule's words -
    with v1's whole block, retired, under "v1". `history` is v2's backtest
    payload, `v1_history` v1's.

      confident, td_floor, chosen_on, grids  the rule's two numbers
               (nfl_sgp2), the day they were chosen, and the grids,
               coverage floor and seasons they were chosen from; grids'
               `chose` and `untouched` (nfl_sgp2.marks) say which periods
               chose the pair and which measure it untouched
      history  v2's backtest (nfl/data/sgp2_backtest.json): per kind, per
               period, its meters, coverage and chance bins; the confident
               games per period; `chosen` (the pair, the objective, its DEV
               figures, how many pairs cleared the coverage floor, and
               `rises` - the rule's "hit rate always rises" claim counted
               against DEV's grid, found after the rule was fixed) and
               `grid` (every pair, per period - report-only); SMALL with the
               game's best TD and v1 on the same games (report-only) - or
               missing, and why, when the file is not this rule's or
               replayed another pair
      live     every sgp-v2 ticket logged before kickoff, graded or pending,
               and `confident_games`, how many of those games were
               confident (each v2 ticket logs whether its game was)
      caveats  v1's sentences, which v2 keeps (its legs, slots, grading,
               meters and est. prices are v1's), the market-is-hard-to-beat
               edge line among them; edge_v2, v2's own no-edge words;
               `rules`, v2's narrowing (confident games only, the pick's
               side only, the TD floor, SMALL's preference, how the two
               numbers were chosen on DEV and measured on the seasons
               after); `objective`; `tickets`, each ticket's slots as v2
               fills them; and `untouched` (nfl_sgp2.UNTOUCHED_NOTE, found
               after the rule was fixed): "untouched" covers the two
               numbers, not SMALL's pick's-team clause, whose motivating
               seasons overlap CONFIRM
      v1       sgp_v1_block: v1's history and live meters, retired
      price_timing  price_timing(): C1-11's when-to-bet sentence, or how many
               games its pre-registered check still waits for
      links    nfl_sgp_links.block(): C1-01's map from a ticket's product
               chance and leg pairs to its chance with same-game links
               (the stake box's fair odds), or why it does not ship
      v3       sgp3_block(): C1-02's shadow MEDIUM - whether the stake box
               shows it, the paired quotes its test needs and the bar
    """
    logged, live = _live(log, sgp2)
    live["confident_games"] = sum(
        1 for p in logged if any(t.get("confident_game") for t in p["tickets"] if t.get("version") == sgp2.VERSION))
    caveats = _v1_caveats()
    caveats.update(edge_v2=sgp2.NO_EDGE, rules=sgp2.rules(), objective=sgp2.OBJECTIVE_NOW,
                   tickets=sgp2.ticket_rules(), untouched=sgp2.UNTOUCHED_NOTE)
    return {
        "version": sgp2.VERSION, "rule": "nfl/engine/nfl_sgp2.py", "kinds": list(sgp2.KINDS),
        "legs": dict(sgp2.LEGS), "stake": sgp.STAKE_UNIT, "use_cap": sgp.USE_CAP,
        "rookie_floor": sgp.ROOKIE_FLOOR,
        "confident": sgp2.CONFIDENT, "td_floor": sgp2.TD_FLOOR, "chosen_on": sgp2.CHOSEN_ON,
        "grids": {"confident": list(sgp2.CONFIDENT_GRID), "td_floor": list(sgp2.TD_FLOOR_GRID),
                  "coverage_min": sgp2.COVERAGE_MIN, "dev": list(sgp2.DEV), "confirm": list(sgp2.CONFIRM),
                  **sgp2.marks((history or {}).get("current_season"))},
        "history": _sgp2_history(history),
        "live": live,
        "caveats": caveats,
        "v1": sgp_v1_block(log, v1_history),
        "price_timing": price_timing(),
        "links": sgp_links.block(),
        "v3": sgp3_block(),
    }
