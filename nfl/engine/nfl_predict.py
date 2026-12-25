"""Predict this NFL week and write everything the app shows.

    python nfl/engine/nfl_predict.py            # sync the current season first
    python nfl/engine/nfl_predict.py --no-sync  # use the snapshot as it is

One run:
  1. refreshes the current season from nflverse (results, the schedule's
     projected starters, injury reports) and its play-by-play's coaching
     approach rows (nfl_approach - data only, no pick reads them yet);
  2. rebuilds every pre-game feature and refits the models season by season,
     exactly as the backtest does, so the record the app prints is the
     record of this procedure;
  3. finds THE WEEK: the one holding the next game still to kick off;
  4. buys prices for it if the cache has none fresh (nfl_odds);
  5. predicts every game of the week that has not started, logs each pick
     (prediction_history.json) - with every player a bettor can back to
     score a touchdown, ranked - and grades every logged pick whose game is
     over;
  6. counts the touchdown meters from the log and the box scores
     (nfl_export.td_meters), puts each listed TD player's last five games
     before kickoff beside him (nfl_form.attach_player_last5), and writes
     nfl/app/data/{week,teams,performance}.json and the standalone page.

Each game still to come also gets its four same-game tickets (nfl_sgp,
sgp-v1: small, rookie, medium, large), built from what its pick was made
with - the blend, the market's consensus prices, the TD list's chances, a
rookie flag from player_games and the anytime-TD prices nfl_odds bought for
it - logged with the pick, and graded from the score and the box score once
the game is over (grade_tickets). week.json's "sgp" block carries each
kind's meters: the backtest's (nfl/data/sgp_backtest.json) and the log's.

FROM 2026-11-24 THE TICKETS ARE V2's (nfl_sgp2, sgp-v2: LIVE_VERSION) -
only a confident game's, from the pick's side and the players the model
rates very likely - built from the same legs, the pick and its chance
(nfl_sgp2.pick_of, the backtest's own pick). v1 is retired: it builds no
more tickets, but every v1 ticket already logged stays in the log as it was
logged (log_pick never drops a ticket of another version) and is graded by
its own version's rule (TICKET_RULES; the grading is v1's for both). The
game shows its v2 tickets as `tickets` and any v1 ones as `tickets_v1`;
"sgp" carries v2's meters with v1's under "v1", retired.

Every TD candidate also carries his anytime-TD `price` (nfl_odds.td_price:
the consensus, its decimal, the book-implied chance with the margin left
in, the best price and book, how many books, when it was seen - or why
there is none), logged with the pick, so a game under way shows the price
it was logged with.

A PICK IS LOGGED ONLY BEFORE KICKOFF. Re-running before a game updates its
entry (the last line before kickoff is the one that counts); once the game
has started the entry is frozen, and a game that started before any run
logged it shows its result with no pick rather than a pick made afterwards.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import nfl_approach as nap
import nfl_first_td as nftd
import nfl_trends as ntr
import nfl_backtest as bt
import nfl_close as nclose
import nfl_data as nd
import nfl_export as nx
import nfl_archive as narchive
import nfl_features as nf
import nfl_form as nform
import nfl_miss_audit as nmiss
import nfl_model as nm
import nfl_news as nnews
import nfl_odds as no
import nfl_td_blend as td_blend
import nfl_sgp3 as sgp3
import nfl_players as nplayers
import nfl_injury_tag as ninj
import nfl_props as nprops
import nfl_returning as nret
import nfl_sgp as sgp
import nfl_sgp2 as sgp2
import nfl_td as ntd
import nfl_weather as nw
import nfl_vacated as nv

LOG = Path(os.environ.get("NFL_PREDICTIONS_LOG") or (nd.DATA / "prediction_history.json"))
LOG_SCHEMA = 1

SHOWN_STATUSES = ("Out", "Doubtful", "Questionable")
STATUS_ORDER = {s: i for i, s in enumerate(SHOWN_STATUSES)}
POSITION_ORDER = ["QB", "RB", "FB", "WR", "TE", "T", "OT", "G", "OG", "C", "OL",
                  "DE", "EDGE", "DT", "NT", "DL", "OLB", "LB", "ILB", "MLB",
                  "CB", "S", "FS", "SS", "DB", "K", "P", "LS"]
INJURIES_PER_TEAM = 8
TD_SHOWN = 3            # most likely scorers shown per team
NO_TICKETS_LOGGED = "No tickets were logged before kickoff."
NO_PRICE = "no price on file"
# The rule that builds the tickets of a game still to come, and each logged
# version's rule, which grades its own tickets (nfl_sgp2 grades as v1 does).
LIVE_VERSION = sgp2.VERSION
TICKET_RULES = {sgp.VERSION: sgp, sgp2.VERSION: sgp2}
NO_LIVE_TICKETS_LOGGED = (f"No {LIVE_VERSION} tickets were logged before kickoff: this game's tickets were "
                          f"built by {sgp.VERSION}, now retired.")
NO_TD_PRICE_LOGGED = "no anytime-TD price was logged with this pick (logged before the TD lists kept one)"
TD_LISTS = ("home_td", "away_td", "home_td_all", "away_td_all")
WEEK_NAMES = {"WC": "Wild Card", "DIV": "Divisional round",
              "CON": "Conference championships", "SB": "Super Bowl"}


def now_utc():
    return pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0))


def stamp(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def naive_utc(t):
    """A timestamp in naive UTC, whether it arrived naive, aware or as text."""
    t = pd.Timestamp(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


# ---------------------------------------------------------------- the week

def current_week(games, now):
    """(season, week, game_type) of the next game to kick off, or of the
    last game played once a season is over."""
    upcoming = games[~games["played"] & (games["kickoff"] > now)]
    row = upcoming.iloc[0] if len(upcoming) else games[games["played"]].iloc[-1]
    return int(row["season"]), int(row["week"]), row["game_type"]


def week_label(week, game_type):
    return WEEK_NAMES.get(game_type, f"Week {week}")


# ---------------------------------------------------------------- the log

def load_log(path=LOG):
    path = Path(path)
    if not path.exists():
        return {"schema": LOG_SCHEMA, "picks": {}}
    log = json.loads(path.read_text())
    if log.get("schema") != LOG_SCHEMA:
        raise ValueError(f"prediction log is schema {log.get('schema')}, expected {LOG_SCHEMA}")
    return log


def save_log(log, path=LOG):
    Path(path).write_text(json.dumps(nx._clean(log), indent=1, sort_keys=True, allow_nan=False) + "\n")


# The numbers frozen at a pick's first log (A1-03): what the owner could
# have seen and bet early in the week, kept so the week's line move can be
# graded later against the real close. Written once, never overwritten.
FIRST_FIELDS = ("pick", "pick_prob", "home_prob", "model_prob", "market_prob", "market_source",
                "model_spread", "market_spread", "model_total", "market_total")
FIRST_MISSING = "first logged before the first numbers were kept"
# C1-11: the first price bought for the moneyline and the spread, beside
# the chances - so the week's price drift is read from the price itself.
FIRST_PRICES = ("home_ml", "away_ml", "spread", "spread_price_home", "spread_price_away", "books")


def code_stamp(directory=None):
    """The first 16 hex of a sha256 over the NFL engine's own Python - every
    *.py directly in nfl/engine/, by name and content, in name order - as
    the MMA log's code_hash (G1-13). Logged with each pick, never shown: it
    lets the live record be split at a change of code (the red-zone and
    vacated-usage features shipped 2026-12-20 mid-week, and the log could not
    tell the picks before from those after)."""
    digest = hashlib.sha256()
    for path in sorted(Path(directory or Path(__file__).resolve().parent).glob("*.py")):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def first_numbers(entry, game, now):
    """The entry's frozen `first` block: kept as logged; made now for a new
    entry (with the price's own time, market.as_of); for an entry logged
    before the block existed, a reason instead of today's numbers dressed
    up as the first ones."""
    if entry.get("first"):
        return entry["first"]
    if entry:
        return {"reason": FIRST_MISSING}
    market = game.get("market") or {}
    return dict({k: game.get(k) for k in FIRST_FIELDS},
                first_prices={k: market.get(k) for k in FIRST_PRICES} if market else None,
                price_as_of=market.get("as_of"), logged=stamp(now))


def log_pick(log, game, now, marks=None):
    """Upsert one pick, only while its game has not started. Returns True if
    written. `marks`: {"code", "data_through"} (G1-13), kept with it."""
    if naive_utc(game["kickoff"]) <= naive_utc(now):
        return False
    entry = log["picks"].get(game["game_id"], {})
    keep = {"first_logged": entry.get("first_logged") or stamp(now), "first": first_numbers(entry, game, now)}
    fields = ("game_id", "season", "week", "game_type", "kickoff", "home", "away",
              "pick", "pick_prob", "home_prob", "model_prob", "market_prob", "market_source",
              "tier", "model_spread", "market_spread", "spread_pick", "model_total",
              "market_total", "total_pick", "home_qb", "away_qb", "market", "home_td", "away_td",
              "home_td_all", "away_td_all", "home_leaders", "away_leaders", "tickets", "first_td",
              "rec_lines")
    out = {k: game.get(k) for k in fields}
    out["tickets"] = logged_tickets(entry.get("tickets"), game.get("tickets"))
    out["qb_log"] = qb_log(entry.get("qb_log"), game, now)
    log["picks"][game["game_id"]] = dict(out, **keep, **(marks or {}), last_logged=stamp(now))
    return True


def qb_log(before, game, now):
    """F1-14: every quarterback a re-log before kickoff named for each side,
    dated - the newest re-log no longer overwrites what the earlier ones
    said. A run naming the same two as the last entry adds nothing."""
    def side(k):
        q = game.get(f"{k}_qb") or {}
        return {"id": q.get("id"), "name": q.get("name"), "source": q.get("source"), "replaced": q.get("replaced")}
    now_entry = {"home": side("home"), "away": side("away")}
    out = list(before or [])
    if not out or {k: out[-1][k] for k in ("home", "away")} != now_entry:
        out.append(dict(now_entry, at=stamp(now)))
    return out


def logged_tickets(before, built):
    """What a re-log before kickoff keeps as the game's tickets: this run's
    `built` (the newest build before kickoff is the one that counts) and,
    in front of it, every ticket logged `before` by another version - a
    retired rule's tickets stay exactly as they were logged, never rebuilt
    and never dropped. None when there are none."""
    built = list(built or [])
    versions = {t.get("version") for t in built}
    kept = [t for t in before or [] if t.get("version") not in versions]
    return (kept + built) or None


def show_tickets(game, tickets):
    """A game's tickets as week.json shows them, from the list logged (or
    built) for it: `tickets`, the LIVE_VERSION ones, or None and why
    (`tickets_reason`); `tickets_v1`, the v1 ones logged before kickoff
    (retired), or None. The ticket objects are the log's own, so grading
    later in the run reaches what is shown. A game whose v2 tickets are all
    unbuilt for one reason (not a confident game) also carries it as
    `tickets_reason`, so it can be said once."""
    tickets = tickets or []
    live = [t for t in tickets if t.get("version") == LIVE_VERSION]
    v1 = [t for t in tickets if t.get("version") == sgp.VERSION]
    game["tickets"], game["tickets_v1"], game["tickets_reason"] = live or None, v1 or None, None
    if not live:
        game["tickets_reason"] = NO_LIVE_TICKETS_LOGGED if v1 else NO_TICKETS_LOGGED
    elif not any(t["built"] for t in live) and len({t.get("reason") for t in live}) == 1:
        game["tickets_reason"] = live[0]["reason"]
    return game


def show_logged(game, logged, tiers):
    """A game under way or over, as its pick was logged before kickoff -
    or with no pick, and why, when none was. Its same-game tickets are the
    logged ones (graded once the box score is in), never rebuilt: a ticket
    built after kickoff could know the game."""
    if not logged:
        game["pick"] = None
        game["no_pick_reason"] = "No pick was logged before kickoff."
        return show_tickets(game, None)
    game.update({k: logged.get(k) for k in (
        "pick", "pick_prob", "home_prob", "model_prob", "market_prob", "market_source",
        "tier", "model_spread", "market_spread", "spread_pick", "model_total",
        "market_total", "total_pick")})
    # The price the pick was made against, not today's - a market
    # logged before the spread and total prices were kept shows
    # them as missing, and why (nfl_odds.with_price_fields).
    if logged.get("market"):
        game["market"] = no.with_price_fields(logged["market"])
    for side in ("home_td", "away_td", "home_td_all", "away_td_all", "home_leaders",
                 "away_leaders"):
        if logged.get(side):
            game[side] = logged[side]
    # The quarterbacks the logged pick was computed with - a
    # replaced starter must not reappear once the game is on.
    for side in ("home", "away"):
        if logged.get(f"{side}_qb"):
            game[f"{side}_qb"] = logged[f"{side}_qb"]
    game["tier_hit_rate"] = (tiers.get(logged.get("tier")) or {}).get("hit_rate")
    game["logged_at"] = logged.get("last_logged")
    # The same ticket objects as the log's, so grade_tickets() later in the
    # run reaches what is shown: v2's as the game's tickets, v1's (retired)
    # beside them.
    return show_tickets(game, logged.get("tickets"))


def _snap_index(snaps, player_ids=None):
    """{game_id: {player name: snaps taken}} from the snap counts. With
    `player_ids`, each player is also keyed ("gsis", his gsis id), for a
    name the snap counts spell differently."""
    if snaps is None or not len(snaps):
        return {}
    taken = snaps["offense_snaps"].fillna(0) + snaps.get("defense_snaps", 0 * snaps["offense_snaps"]).fillna(0)
    gsis = [None] * len(snaps)
    if player_ids is not None and len(player_ids) and "pfr_player_id" in snaps:
        ids = player_ids.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"]
        gsis = snaps["pfr_player_id"].map(ids).tolist()
    out = {}
    for gid, name, g, n in zip(snaps["game_id"], snaps["player"], gsis, taken):
        game = out.setdefault(gid, {})
        game[name] = game.get(name, 0) + float(n)
        if isinstance(g, str):
            game[("gsis", g)] = game.get(("gsis", g), 0) + float(n)
    return out


def _played(snap_index, gid, pick):
    """True / False once the game's snap counts are in, None before."""
    game = snap_index.get(gid)
    if game is None:
        return None
    return game.get(pick.get("name"), 0) > 0 or game.get(("gsis", pick.get("gsis_id")), 0) > 0


def _grade_td(entries, tds, snap_index, gid):
    """Scored or not from the box score; a player with no box line scored
    nothing if he took a snap, and is marked played=False if he did not.
    False when it must wait: no box line and no snap counts yet."""
    if any(t.get("gsis_id") not in tds and _played(snap_index, gid, t) is None for t in entries):
        return False
    for pick in entries:
        if pick.get("gsis_id") in tds:
            pick["scored"] = bool(tds[pick["gsis_id"]] >= 1)
        elif _played(snap_index, gid, pick):
            pick["scored"] = False
        else:
            pick["played"], pick["scored"] = False, None
    return True


def grade_touchdowns(log, player_games, snaps=None):
    """Mark each logged touchdown pick scored or not, once its game's box
    score and snap counts are in (results arrive hours before player
    statistics). Every probability was IF HE PLAYS: a pick who took no
    snap is marked played=False and left out of the record, not counted
    as a miss."""
    if player_games is None or not len(player_games):
        return 0
    by_game = player_games.groupby("game_id")
    snap_index = _snap_index(snaps)
    graded = 0
    for gid, p in log["picks"].items():
        if not p.get("final") or p.get("td_graded") or gid not in by_game.groups:
            continue
        box = by_game.get_group(gid)
        tds = dict(zip(box["player_id"], box["rushing_tds"].fillna(0) + box["receiving_tds"].fillna(0)))
        picks = [t for side in ("home_td", "away_td") for t in (p.get(side) or [])]
        if not _grade_td(picks, tds, snap_index, gid):
            continue                  # no box line and no snap counts yet: wait
        p["td_graded"] = True
        graded += 1
    return graded


def grade_touchdown_lists(log, player_games, snaps=None, player_ids=None):
    """The whole bettable list logged before kickoff (home_td_all,
    away_td_all), graded as the top three are: scored or not, or
    played=False for a player who took no snap. Most of the list has no box
    line, so a game waits for its snap counts; a player whose name the snap
    counts spell differently is found by his id (player_ids). Its own flag,
    td_all_graded, so the top three are graded on the same clock as ever."""
    if player_games is None or not len(player_games):
        return 0
    by_game = player_games.groupby("game_id")
    snap_index = _snap_index(snaps, player_ids)
    graded = 0
    for gid, p in log["picks"].items():
        lists = [p.get(side) for side in ("home_td_all", "away_td_all") if p.get(side) is not None]
        if not lists or not p.get("final") or p.get("td_all_graded") or gid not in by_game.groups:
            continue
        box = by_game.get_group(gid)
        tds = dict(zip(box["player_id"], box["rushing_tds"].fillna(0) + box["receiving_tds"].fillna(0)))
        if not _grade_td([t for entries in lists for t in entries], tds, snap_index, gid):
            continue
        p["td_all_graded"] = True
        graded += 1
    return graded


def grade_tickets(log, player_games, snaps=None, player_ids=None):
    """Grade every logged same-game ticket (nfl_sgp.grade_ticket) once its
    game is final and the box score and snap counts are in: WIN, SPREAD and
    TOTAL from the final score (a tie or a push voids), TD from the box
    score's rushing + receiving touchdowns - nfl_td's label - and a TD leg
    on a player who took no snap voided, as Stake voids a player listed
    inactive: his chance was IF HE PLAYS. A ticket is then graded on the
    legs that stand, at their logged prices (`payout`). Each ticket gets
    result (won / lost / void), leg_results, payout and chance_graded, in
    place; the game its own flag, tickets_graded, so it is graded once.
    Each ticket is graded by its own version's rule (TICKET_RULES - a v1
    ticket logged before v2 by v1's, a v2 one by v2's, which grades as v1
    does); a ticket of a version not listed there is left ungraded."""
    if player_games is None or not len(player_games):
        return 0
    by_game = player_games.groupby("game_id")
    snap_index = _snap_index(snaps, player_ids)
    graded = 0
    for gid, p in log["picks"].items():
        tickets = p.get("tickets")
        if not tickets or not p.get("final") or p.get("tickets_graded") or gid not in by_game.groups:
            continue
        box = by_game.get_group(gid)
        tds = dict(zip(box["player_id"], box["rushing_tds"].fillna(0) + box["receiving_tds"].fillna(0)))
        # C1-02: a v3 shadow's TD legs too, so it is graded with the game.
        legs = {leg["gsis_id"]: leg for t in tickets for x in (t, t.get("shadow_v3") or {})
                for leg in x.get("legs") or [] if leg["kind"] == "TD"}
        played = {g: True if g in tds else _played(snap_index, gid, leg) for g, leg in legs.items()}
        if any(v is None for v in played.values()):
            continue                  # no box line and no snap counts yet: wait
        # nfl_sgp.outcome's players: everyone who played; one absent did not.
        players = {g: float(tds.get(g, 0.0)) for g, v in played.items() if v}
        result = sgp.outcome(p["home"], p["away"], p["final"]["home"], p["final"]["away"], players)
        for t in tickets:
            rule = TICKET_RULES.get(t.get("version"))
            if rule is not None:
                t.update(rule.grade_ticket(t, result))
            if t.get("shadow_v3"):         # C1-02: report-only, never in v2's meters
                t["shadow_v3"] = sgp3.grade_ticket(t["shadow_v3"], result)
        p["tickets_graded"] = True
        graded += 1
    return graded


def td_record_lines(log, player_games, snaps, player_ids):
    """Who played offence in every logged game whose touchdown picks are
    graded, and his touchdowns: nfl_td.player_lines() of those games. The
    snap counts call some backs HB (2025 on); they are RB here."""
    gids = {gid for gid, p in log.get("picks", {}).items() if p.get("td_graded")}
    empty = pd.DataFrame(columns=["game_id", "gsis_id", "name", "team", "position", "in_snaps",
                                  "has_stats", "tds"])
    if not gids or player_games is None or snaps is None or not len(snaps):
        return empty
    sn = snaps[snaps["game_id"].isin(gids)].copy()
    if not len(sn):
        return empty
    sn.loc[sn["position"] == "HB", "position"] = "RB"
    if player_ids is None:
        player_ids = pd.DataFrame(columns=["gsis_id", "pfr_id"])
    return ntd.player_lines(player_games[player_games["game_id"].isin(gids)], sn, player_ids)


def grade(log, games):
    """Fill in the result of every logged pick whose game is final."""
    finals = games[games["played"]].set_index("game_id")
    graded = 0
    for gid, p in log["picks"].items():
        if gid not in finals.index or p.get("final"):
            continue
        g = finals.loc[gid]
        hs, as_ = int(g["home_score"]), int(g["away_score"])
        p["final"] = {"home": hs, "away": as_}
        margin = hs - as_
        if margin == 0:
            p["correct"], p["void"] = None, True
        else:
            winner = p["home"] if margin > 0 else p["away"]
            p["correct"] = winner == p["pick"]
        sp = p.get("spread_pick")
        if sp and p.get("market_spread") is not None:
            cover = margin - p["market_spread"]     # > 0: home covered
            p["spread_correct"] = None if cover == 0 else ((cover > 0) == (sp["team"] == p["home"]))
        tp = p.get("total_pick")
        if tp and p.get("market_total") is not None:
            over = (hs + as_) - p["market_total"]
            p["total_correct"] = None if over == 0 else ((over > 0) == (tp["side"] == "OVER"))
        graded += 1
    return graded


# ---------------------------------------------------------------- one game

def _num(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def injuries_for(injuries, season, week, team):
    if injuries is None or injuries.empty:
        return []
    rows = injuries[(injuries["season"] == season) & (injuries["week"] == week)
                    & (injuries["team"] == team) & injuries["report_status"].isin(SHOWN_STATUSES)]
    out = []
    for r in rows.itertuples(index=False):
        pos = r.position if isinstance(r.position, str) else ""
        out.append({"name": r.full_name, "position": pos, "status": r.report_status,
                    "injury": r.report_primary_injury if isinstance(r.report_primary_injury, str) else None,
                    "gsis_id": r.gsis_id if isinstance(r.gsis_id, str) else None})
    out.sort(key=lambda i: (STATUS_ORDER.get(i["status"], 9),
                            POSITION_ORDER.index(i["position"]) if i["position"] in POSITION_ORDER else 99,
                            i["name"]))
    return out


def qb_info(row, side, state, names):
    qb_id = row[f"{side}_qb_used"]
    if not isinstance(qb_id, str):
        if row.get(f"{side}_qb_source"):   # a starter ruled out with no one to name
            return {"id": None, "name": "unnamed backup", "rating": _num(row[f"{side}_qb_rating"]),
                    "starts": 0, "source": row[f"{side}_qb_source"], "change": True}
        return None
    name = names.get(qb_id) or (row.get(f"{side}_qb") if row.get(f"{side}_qb_source") != "replaced" else None)
    return {"id": qb_id, "name": name, "rating": _num(row[f"{side}_qb_rating"]),
            "starts": int(row[f"{side}_qb_starts"]), "source": row[f"{side}_qb_source"],
            "change": bool(row[f"{side}_qb_change"])}


# A starter listed Doubtful counts as out (A1-01 step 1): the backtest read
# the quarterback who actually started, and a Doubtful starter almost never
# does, so feeding him to the model live was the one input the backtest
# never saw. Questionable stays "he starts" until step 2 is measured.
RULED_OUT = ("Out", "Doubtful")


def ruled_out_qbs(injuries, season, week, team):
    """gsis ids and names of the team's quarterbacks listed Out or Doubtful
    this week."""
    return {(i["gsis_id"], i["name"]) for i in injuries_for(injuries, season, week, team)
            if i["position"] == "QB" and i["status"] in RULED_OUT}


def why_replaced(injuries, season, week, team, qb_id, name):
    """Why a projected starter was replaced, in the card's words: his
    injury-report status, else that he is off the active roster."""
    for i in injuries_for(injuries, season, week, team):
        if i["position"] == "QB" and i["status"] in RULED_OUT and (i["gsis_id"] == qb_id or (name and i["name"] == name)):
            return f"listed {i['status']}"
    return "off the active roster"


def off_roster(rosters, season, week):
    """gsis ids whose latest weekly roster row this season, up to this week,
    is anything but active - injured reserve and the other reserve lists
    are not on the injury report, so this is where they show."""
    if rosters is None or not len(rosters):
        return set()
    r = rosters[(rosters["season"] == season) & (rosters["week"] <= week)].sort_values("week")
    latest = r.groupby("gsis_id").tail(1)
    # A game-day inactive from an earlier week says nothing about this one.
    gone = latest[(latest["status"] != "ACT") & ~((latest["status"] == "INA") & (latest["week"] != week))]
    return set(gone["gsis_id"].dropna())


def stand_in(state, team, season, ruled_out, elsewhere, names):
    """Who starts when the projected starter cannot: the quarterback who most
    recently threw for THIS team THIS season (a last starter from another
    season may have moved on - Kirk Cousins was Atlanta's last starter of
    2025 and Las Vegas's starter in 2026), is not ruled out himself and is
    not another team's starter this week. None when nobody qualifies: the
    model then reads a replacement-level unknown."""
    out_ids = {i for i, _ in ruled_out if i}
    out_names = {n for _, n in ruled_out if n}
    for s, _kick, qb, dropbacks in reversed(state.get("team_qbs", {}).get(team, [])):
        if s != season:
            break
        if dropbacks < 5 or qb in out_ids or names.get(qb) in out_names or qb in elsewhere:
            continue
        return qb
    return None


def replace_ruled_out(row, state, injuries, names, season, week, elsewhere=frozenset(),
                      unavailable=frozenset()):
    """If a projected starter is listed Out or Doubtful - or is off the active roster
    (`unavailable`: injured reserve and the like) - start stand_in()
    instead. `elsewhere` is every other game's projected starters this week.
    Returns (row, {side: name of the quarterback replaced})."""
    replaced = {}
    for side in ("home", "away"):
        qb_id = row[f"{side}_qb_used"]
        out = ruled_out_qbs(injuries, season, week, row[side])
        out |= {(q, names.get(q)) for q in unavailable}
        name = names.get(qb_id)
        if not isinstance(qb_id, str) or not (qb_id in {i for i, _ in out} or (name and name in {n for _, n in out if n})):
            continue
        alt = stand_in(state, row[side], season, out | {(qb_id, name)}, elsewhere, names)
        row = nf.with_quarterback(row, side, alt, state, "replaced")
        replaced[side] = name or qb_id
    return row, replaced


def predict_game(row, models, market, tiers):
    """The blended numbers for one game that has not started."""
    market_p = market.get("home_prob") if market else None
    spread_p = (float(nm.spread_prob(market["spread"]))
                if market and market.get("spread") is not None else None)
    if market_p is None:
        market_p = spread_p
    frame = row.to_frame().T.infer_objects()
    p = models.predict(frame, market_p=[market_p if market_p is not None else np.nan],
                       spread_p=[spread_p if spread_p is not None else np.nan]).iloc[0]
    home_prob = float(p["blend_prob"])
    pick_home = home_prob >= 0.5
    pick_prob = home_prob if pick_home else 1 - home_prob
    tier = bt.tier_of(pick_prob)
    out = {
        "home_prob": home_prob, "model_prob": float(p["model_prob"]), "market_prob": market_p,
        "market_source": market.get("source") if market else None,
        "pick": row["home"] if pick_home else row["away"], "pick_prob": pick_prob,
        "tier": tier, "tier_hit_rate": (tiers.get(tier) or {}).get("hit_rate"),
        "model_spread": float(p["margin"]), "model_total": float(p["total_pred"]),
        "market_spread": market.get("spread") if market else None,
        "market_total": market.get("total") if market else None,
        "spread_pick": None, "total_pick": None,
    }
    if out["market_spread"] is not None:
        gap = out["model_spread"] - out["market_spread"]
        team = row["home"] if gap > 0 else row["away"]
        line = -out["market_spread"] if team == row["home"] else out["market_spread"]
        out["spread_pick"] = {"team": team, "line": line, "edge": abs(gap)}
    if out["market_total"] is not None:
        gap = out["model_total"] - out["market_total"]
        out["total_pick"] = {"side": "OVER" if gap > 0 else "UNDER", "line": out["market_total"], "edge": abs(gap)}
    return out


def weather_total(game, row, model, store):
    """The model's total and its side of the market's total read the game's
    weather (nfl_weather.total_for, the latest forecast): model_total
    becomes the weather total, model_total_no_weather keeps predict_game()'s,
    and total_weather says which the card shows. A game in the open with no
    forecast on file (or no weather model) keeps the total without weather."""
    game["model_total_no_weather"] = game.get("model_total")
    game["total_weather"] = False
    if model is None or game.get("model_total") is None:
        return game
    t = float(nw.total_for(model, row.to_frame().T.infer_objects(), store)[0])
    if not np.isfinite(t):
        return game
    game["model_total"], game["total_weather"] = t, True
    if game.get("market_total") is not None:
        gap = t - game["market_total"]
        game["total_pick"] = {"side": "OVER" if gap > 0 else "UNDER", "line": game["market_total"], "edge": abs(gap)}
    return game


# ---------------------------------------------------------------- the run

def run(sync=True, now=None, out_dir=nx.APP_DATA, log_path=LOG, log=print,
        cache_path=no.CACHE, api_key=None, news_path=nnews.CACHE, sgp_history=nx.SGP_HISTORY,
        sgp2_history=nx.SGP2_HISTORY):
    now = naive_utc(now) if now is not None else now_utc()
    synced = None
    if sync:
        try:
            nd.sync(log=log)
            synced = stamp(now)
        except Exception as err:   # an outage must not stop a card going out
            log(f"   [sync] failed, using the snapshot on file: {err}")
        try:   # this season's play-by-play (~18 MB, a few seconds); not read by the picks yet
            nap.sync(log=log)
        except Exception as err:
            log(f"   [approach] failed, keeping the snapshot on file: {err}")
        try:   # the same file again, one row a game: which side scored the first touchdown
            nftd.sync(log=log)
        except Exception as err:
            log(f"   [first TD] failed, keeping the snapshot on file: {err}")
    games = nd.load_games()
    frame, state = nf.build_with_state(games, nd.load_team_games(), nd.load_qb_games(), nm.ELO)
    frame["market_prob"] = bt.market_prob(frame)
    preds, models = nm.walk_forward(frame, keep_models=True)
    backtest = nm.backtest(frame, preds)
    confirm = f"{bt.CONFIRM[0]}-{bt.CONFIRM[1]}"
    tiers = backtest["tiers"][confirm]

    season, week, game_type = current_week(games, now)
    try:   # each side's chance of the first touchdown (shipped by experiments/first_td_test.py)
        first_td_live, first_td_sides = nftd.live(frame, preds, season), nftd.sides()
    except Exception as err:   # never stops a card going out
        log(f"   [first TD] failed, no chance shown: {err}")
        first_td_live, first_td_sides = None, {}
    # G1-13: the engine's code and the last game its data holds, logged
    # with each pick (never shown).
    marks = {"code": code_stamp(), "data_through": stamp(games[games["played"]]["kickoff"].max())
             if games["played"].any() else None}
    slate = frame[(frame["season"] == season) & (frame["week"] == week)].sort_values(["kickoff", "game_id"])
    log(f"   {season} {week_label(week, game_type)}: {len(slate)} games")

    cache = no.load(cache_path)
    upcoming = frame[~frame["played"] & (frame["kickoff"] > now)][["away", "home", "kickoff"]]
    clock = now.tz_localize("UTC").to_pydatetime()
    no.refresh(cache, upcoming, api_key=api_key, log=log, now=clock)
    # B1-19: the month's credits, read only when a key can spend them.
    key_set = bool((api_key if api_key is not None else os.environ.get("ODDS_API_KEY", "")).strip())
    no.refresh_td(cache, upcoming, api_key=api_key, log=log, now=clock,
                  plan=no.month_plan(games, clock, cache, log) if key_set else None)
    # F1-14's probe: on the dispatcher's runs before a kickoff window only,
    # for two game weeks, what ESPN says about each game's quarterbacks.
    if os.environ.get("ODDS_REFRESH") in ("lines", "final"):
        import probe_qb
        probe_qb.probe(games, now, log=log)
    # F1-20: when the schedule's posted lines (the fallback price) and
    # projected QBs were first seen as they are now.
    moved = no.note_schedule(cache, games[~games["played"] & (games["kickoff"] > now)], now=clock)
    if synced:      # F1-16: the last time nflverse's files came in, kept across runs
        cache.setdefault("synced", {})["nflverse"] = synced
    if moved:
        log(f"   [odds] the schedule's posted line is new or moved for {len(moved)} games")
    no.save(cache, cache_path)

    qb_names = _qb_names(games)
    injuries = nd.load_injuries()
    players = nplayers.PlayerData(injuries=injuries)
    players.set_schedule(games)
    first_seasons = sgp.first_seasons(players.offense)      # the rookie flag (nfl_sgp.is_rookie)
    aliases = _roster_names_by_id(players.rosters, season)  # the names a TD price is matched on
    td_lines = ntd.load_lines()          # also each listed player's last five (nfl_form)
    td_built = ntd.build_with_state(games, td_lines)
    td_report = ntd.report(td_built[0], ntd.walk_forward(td_built[0]))
    # The forecast for each open-air game of the week (Open-Meteo, free),
    # and the played games' weather for the store; offline, what is stored.
    weather = nw.refresh(frame, now, set(slate["game_id"]), log=log) if sync else nw.load()
    roof = dict(zip(frame["game_id"], frame["roof_class"]))
    try:   # the touchdown chances read the weather (the owner's instruction; nfl_td.WEATHER_FEATURES)
        td_live = ntd.fit_live(season, games=games, built=td_built, roof=roof, weather=weather)
    except Exception as err:   # never stops a card going out
        log(f"   [weather] touchdown chances without the weather: {err}")
        td_live = ntd.fit_live(season, games=games, built=td_built)
    try:   # the game total reads the weather (the owner's choice; nfl_weather.fit_total)
        wx_total = nw.fit_total(frame, season, weather)
        wx_record = nw.total_record(frame, weather, season)
    except Exception as err:
        log(f"   [weather] the total without the weather: {err}")
        wx_total, wx_record = None, {}
    td_ships = ntd.shipped_groups(td_report)
    props_built = nprops.build_with_state(games, nprops.load_lines(), listed=td_built[1]["listed"],
                                          injuries=injuries, last=td_built[1]["last_table"])
    props_preds = nprops.walk_forward(props_built[0])
    props_report = nprops.report(props_built[0], props_preds)
    props_live = nprops.fit_live(season, games=games, built=props_built, preds=props_preds)
    news = nnews.load(news_path)
    if sync:   # the feeds are read where the internet is open - the runner
        nnews.refresh(news, log=log, now=clock)
        nnews.save(news, news_path)
    history = load_log(log_path)
    out_games = []
    for _, row in slate.iterrows():
        kickoff = pd.Timestamp(row["kickoff"])
        status = "final" if row["played"] else ("in progress" if kickoff <= now else "upcoming")
        market = no.market_for(cache, row, now=clock)
        # The whole list: the QB check below must see a Doubtful starter even
        # when eight teammates are listed Out ahead of him; only the display
        # is cut to INJURIES_PER_TEAM.
        full_injuries = {s: injuries_for(injuries, season, week, row[s]) for s in ("home", "away")}
        game = {
            "game_id": row["game_id"], "season": season, "week": week, "game_type": row["game_type"],
            "kickoff": stamp(kickoff), "status": status,
            "home": row["home"], "away": row["away"],
            "home_name": nd.TEAMS[row["home"]][0], "away_name": nd.TEAMS[row["away"]][0],
            "neutral": bool(row["neutral"]), "div_game": bool(row["div_game"]),
            "roof": row["roof"] if isinstance(row["roof"], str) else row["roof_class"],
            "stadium": row["stadium"] if isinstance(row["stadium"], str) else None,
            "weather": nw.card(row["game_id"], row["roof_class"], weather),
            "home_rest": _num(row["home_rest_days"]), "away_rest": _num(row["away_rest_days"]),
            "elo": {"home": _num(row["home_elo"]), "away": _num(row["away_elo"])},
            "home_qb": qb_info(row, "home", state, qb_names),
            "away_qb": qb_info(row, "away", state, qb_names),
            # Each of the last five with our call before it, from the log.
            "home_form": nform.form(games, row["home"], kickoff, season, picks=history["picks"]),
            "away_form": nform.form(games, row["away"], kickoff, season, picks=history["picks"]),
            "home_injuries": full_injuries["home"][:INJURIES_PER_TEAM],
            "away_injuries": full_injuries["away"][:INJURIES_PER_TEAM],
            "home_injuries_total": len(full_injuries["home"]),
            "away_injuries_total": len(full_injuries["away"]),
            # C1-08: every listed player's status by gsis id, both sides,
            # uncut - what a ticket's touchdown leg badges.
            "injury_status": {i["gsis_id"]: i["status"] for s in ("home", "away")
                              for i in full_injuries[s] if i.get("gsis_id")},
            "market": market,
        }
        key = nplayers.for_game(players, row, season, week, kickoff)
        game["home_players"], game["away_players"] = key["home"], key["away"]
        game["alerts"] = key["alerts"]
        named = {p["name"] for side in ("home", "away") for grp in ("offense", "defense")
                 for p in key[side][grp]}
        named |= _roster_names(players, season, (row["home"], row["away"]))
        game["news"] = nnews.for_game(news, (row["home"], row["away"]), named,
                                      kickoff.tz_localize("UTC").to_pydatetime())
        if status == "final":
            game["score"] = {"home": int(row["home_score"]), "away": int(row["away_score"])}
        if status == "upcoming":
            elsewhere = {q for _, r in slate.iterrows() if r["game_id"] != row["game_id"]
                         for q in (r["home_qb_used"], r["away_qb_used"]) if isinstance(q, str)}
            row, replaced = replace_ruled_out(row, state, injuries, qb_names, season, week, elsewhere,
                                              off_roster(players.rosters, season, week))
            before = {side: (game[f"{side}_qb"] or {}) for side in replaced}
            for side, name in replaced.items():
                game[f"{side}_qb"] = qb_info(row, side, state, qb_names)
                game[f"{side}_qb"]["replaced"] = name
                game[f"{side}_qb"]["replaced_why"] = why_replaced(
                    injuries, season, week, row[side], before[side].get("id"), name)
            game.update(predict_game(row, models[season], market, tiers))
            nftd.attach(game, first_td_live)     # the first-TD side reads the total without weather
            wx_in = nw.game_inputs(row["game_id"], row["roof_class"], weather)
            weather_total(game, row, wx_total, weather)
            game["td_weather"] = wx_in is not None and td_live.weather is not None
            out_now = off_roster(players.rosters, season, week)
            rec_proj = {}
            for side in ("home", "away"):
                game[f"{side}_td"], game[f"{side}_td_all"] = touchdown_picks(
                    td_live, players, row, side, game, market, full_injuries[side], out_now, season,
                    week, ships=td_ships, weather=wx_in)
                proj, game[f"{side}_leaders"] = yardage(props_live, players, row, side, game, market,
                                                        full_injuries[side], out_now, season, week,
                                                        td_live=td_live,
                                                        tags=ninj.tags_for(injuries, season, week, row[side]),
                                                        returning=nret.returned(ntd.listed_for(
                                                            td_live, row["game_id"], row[side],
                                                            nret.ids_for(injuries, games, row["game_id"],
                                                                         row[side]))))
                for p in game[f"{side}_players"]["offense"] + game[f"{side}_td"]:
                    if p.get("gsis_id") in proj:
                        p["proj"] = proj[p["gsis_id"]]
                rec_proj.update({g: v.get("rec_yds") for g, v in proj.items()})
            td_prices = no.td_prices_for(cache, row["away"], row["home"], kickoff,
                                         _td_names(game, aliases), now=clock)
            attach_td_prices(game, td_prices)
            # B1-19: the books' receiving-yards line beside our projection -
            # logged, never shown as a pick.
            game["rec_lines"] = no.yards_lines_for(cache, row["away"], row["home"], kickoff,
                                                   _yards_names(game, rec_proj, aliases), rec_proj, now=clock)
            game["tickets"] = game_tickets(game, market, td_prices, first_seasons)
            log_pick(history, game, now, marks)
            # v2's as built, with any v1 tickets logged before (kept, retired).
            show_tickets(game, (history["picks"].get(row["game_id"]) or {}).get("tickets") or game["tickets"])
        else:
            show_logged(game, history["picks"].get(row["game_id"]), tiers)
            nftd.attach(game, first_td_live, history["picks"].get(row["game_id"]), first_td_sides)
        for side in ("home", "away"):
            qb = game[f"{side}_qb"]
            if qb:
                hurt = [i for i in full_injuries[side]
                        if i["position"] == "QB" and (i["gsis_id"] == qb["id"] or i["name"] == qb["name"])
                        and i["status"] in ("Out", "Doubtful")]
                qb["injury_status"] = hurt[0]["status"] if hurt else None
        out_games.append(game)

    graded = grade(history, games)
    nclose.attach(history, games)       # G1-05: the closing price beside each graded pick
    grade_touchdowns(history, players.offense, players.snaps)
    player_ids = nd.load_player_ids()
    grade_touchdown_lists(history, players.offense, players.snaps, player_ids)
    grade_yards(history, players.offense, players.snaps)
    tickets_graded = grade_tickets(history, players.offense, players.snaps, player_ids)
    save_log(history, log_path)
    # G1-09: the data-quality audit of every graded pick, beside the log (a flag never voids a pick).
    nmiss.audit(history, games, path=Path(log_path).with_name("miss_audit.json"))
    td_meters = nx.td_meters(history, td_record_lines(history, players.offense, players.snaps, player_ids))
    # Each listed player's last five games before kickoff - shown, never logged.
    td_ids = {p.get("gsis_id") for g in out_games for k in TD_LISTS for p in g.get(k) or []}
    td_history = nform.PlayerHistory(td_lines, games, ids=td_ids)
    for game in out_games:
        nx.attach_td_meters(game, td_meters)
        show_td_prices(game)          # after save_log: a pick logged before prices says so, unlogged
        nform.attach_player_last5(game, td_history)
    log(f"   logged {sum(1 for g in out_games if g['status'] == 'upcoming')} picks, graded {graded}; "
        f"same-game tickets graded for {tickets_graded} games")

    last_played = games[games["played"]]["kickoff"].max()
    trained_on = models[season].trained_on
    cav = nx.caveats(backtest, td_report, props_report, week, game_type)
    # Past weeks keep their full cards: the week week.json holds now is
    # archived before another week replaces it (nfl_archive.py).
    narchive.roll(Path(out_dir) / "week.json", {"season": season, "week": week, "game_type": game_type},
                  games, Path(out_dir) / "weeks")
    try:   # never stops a card going out
        trends = ntr.payload(games, season, now, first_td_sides)
    except Exception as err:
        log(f"   [trends] failed, none shown: {err}")
        trends = None
    nx.write("week", {
        "season": season, "week": week, "game_type": game_type, "label": week_label(week, game_type),
        "sources": nx.sources(cache, news),
        "games": out_games, "data_through": nd.eastern_day(last_played), "trained_on": trained_on,
        "byes": byes(slate, game_type),
        "tiers": tiers, "value_enabled_at": backtest["value"]["enabled_at"],
        # The model's side on the spread and the total is shown only once its
        # backtest gate opens (nfl_backtest.line_gate); until then the app
        # prints the market and model numbers and no side.
        "spread_enabled_at": backtest.get("spread_enabled_at"),
        "total_enabled_at": backtest.get("total_enabled_at"),
        # The model's spread and total sides' backtest record, printed under
        # the side the bet board marks as ours (the owner's choice, 2026-12-24).
        "line_record": {"spread": backtest.get("spread"), "total": backtest.get("total"),
                        # the weather total's side, read with the forecast issued the day before
                        # kickoff (nfl_weather.total_record): printed under a total that reads weather
                        "total_weather": wx_record or None},
        # Which pre-registered tests measured the weather the total and the
        # touchdown chances read, and their verdicts (nfl_weather.verdicts).
        "weather_model": nw.verdicts(),
        "caveats": cav, "as_of": stamp(now),
        "sgp": nx.sgp_block(history, nx.load_sgp_history(sgp2_history), nx.load_sgp_history(sgp_history)),
        "first_td": nftd.record(),
        # The Upsets filter's past record (engine/experiments/upset_record_test.py).
        "upset_record": nx.upset_record(),
        # Each team's record this season against the spread, the total and
        # the first touchdown: history the owner reads, never a pick input.
        "trends": trends,
    }, out_dir)
    if trends is not None and Path(out_dir).resolve() == Path(nx.APP_DATA).resolve():
        # nfl/TRENDS.md, the same records as a page to read on GitHub (the real run only).
        (Path(nx.APP_DATA).parent.parent / "TRENDS.md").write_text(ntr.markdown(trends, stamp(now)) + "\n")
    teams = teams_payload(games, state, qb_names, now, season, players)
    for t in teams["teams"]:
        t["td_meters"] = nx.team_td_meters(td_meters, t["team"])
    nx.write("teams", teams, out_dir)
    nx.write("performance", {
        "backtest": backtest, "track_record": nx.track_record(history, games), "td": td_report,
        "td_meters": td_meters,
        "td_vs_books": nx.td_vs_books(history),
        "props": props_report,
        "trained_on": trained_on, "caveats": cav, "data_through": nd.eastern_day(last_played),
    }, out_dir)
    narchive.refresh(games, Path(out_dir) / "weeks")
    nx.write("history", nx.history_payload(history, archive_dir=Path(out_dir) / "weeks"), out_dir)
    return out_games


def touchdown_picks(live, players, row, side, game, market, injuries, off, season, week, ships=(),
                    weather=None):
    """(the team's TD_SHOWN most likely scorers, every player a bettor can
    back to score) for a game still to come.

    The whole list is every QB, RB, FB, WR and TE who may play
    (_roster_now(): the team's latest roster, active players and last
    week's inactives) through nfl_td.predict_roster, ranked; its first
    TD_SHOWN with a chance are the top three. A player outside the measured
    groups (`ships`) is listed with prob None. The team's expected points are the market's (its total and
    spread) when there is a price, else the model's own; players listed Out
    or off the active roster are left out, Doubtful and Questionable ones
    kept and marked - every probability is conditional on the player playing.
    Those listed Out or Doubtful are also who else is out (listed_out()):
    their carries and targets are read as going to the others. `weather`:
    the game's nfl_weather inputs, read by the touchdown model's weather
    learner (nfl_td.predict_team)."""
    home = side == "home"
    implied, _against = _implied(game, market, home)
    status, exclude, roster = _who_plays(players, row, side, injuries, off, season, week)
    full = ntd.predict_roster(live, row[side], implied, home, exclude=exclude, roster=roster,
                              bettable=_bettable(players, row, side, season, week),
                              playoff=row["game_type"] != "REG", ships=ships, game_id=row["game_id"],
                              out_ids=listed_out(injuries), weather=weather)
    entries = [{"gsis_id": p["gsis_id"], "name": p["name"], "position": p["position"],
                "prob": p["prob"], "tds_season": p["tds_season"], "games_season": p["games_season"],
                "status": status.get(p["gsis_id"], "active")} for p in full]
    every = [dict(e, rank=p["rank"], group=p["group"]) for e, p in zip(entries, full)]
    # The top three are priced players only: a team with fewer than three
    # chances shows fewer picks, as predict_team() always gave.
    return [e for e in entries if e["prob"] is not None][:TD_SHOWN], every


def game_legs(game, market, td_prices, first):
    """Every candidate leg of a game still to come (nfl_sgp.game_legs), from
    what its pick was made with - the inputs the backtests
    (experiments/nfl_sgp_backtest.py, nfl_sgp2_backtest.py) replay, read
    live:

      WIN     the blend's home_prob; its price the market's moneyline
      SPREAD  the market's spread and its consensus prices at that line
      TOTAL   the market's total and its consensus prices at that line
      TD      every listed player's chance (home_td_all, away_td_all: a
              chance only where his usage group ships), his rookie flag
              (nfl_sgp.is_rookie on `first`, nfl_sgp.first_seasons of
              player_games) and his anytime-TD price (`td_prices`,
              nfl_odds.td_prices_for)

    American prices are converted to decimal for the rule."""
    m = market or {}
    dec = sgp.decimal_from_american
    td = []
    for side in ("home", "away"):
        for p in game.get(f"{side}_td_all") or []:
            td.append({"gsis_id": p["gsis_id"], "name": p["name"], "position": p["position"],
                       "team": game[side], "prob": p["prob"],
                       "rookie": sgp.is_rookie(first, p["gsis_id"], game["season"]),
                       "decimal": dec((td_prices.get(p["gsis_id"]) or {}).get("price"))})
    # C1-05 with B1-01: once B1-01's test passes, a priced TD chance is the
    # books blend before the legs are ranked (nfl_td_blend); until then, as is.
    td = td_blend.blend_candidates(td, {g: no.td_price(v) for g, v in (td_prices or {}).items()},
                                   game.get("kickoff"))
    legs = sgp.game_legs(game["home"], game["away"], p_home=game.get("home_prob"),
                         spread_line=m.get("spread"),
                         home_spread_price=dec(m.get("spread_price_home")),
                         away_spread_price=dec(m.get("spread_price_away")),
                         total_line=m.get("total"), over_price=dec(m.get("total_price_over")),
                         under_price=dec(m.get("total_price_under")),
                         home_ml=dec(m.get("home_ml")), away_ml=dec(m.get("away_ml")), td=td)
    blended = {f"TD:{c['gsis_id']}": c["p_model"] for c in td if c.get("blended")}
    for leg in legs:
        if leg["key"] in blended:
            leg["p_model"] = blended[leg["key"]]      # the model's own chance, kept beside the blend
    return legs


def game_tickets(game, market, td_prices, first, version=LIVE_VERSION):
    """The four same-game tickets of a game still to come, from its legs
    (game_legs) by the rule `version` names - LIVE_VERSION's (sgp-v2) unless
    asked: nfl_sgp2.build_tickets with the pick and its chance
    (nfl_sgp2.pick_of of the blend's home_prob - nfl_predict's own pick, and
    the backtest's), so a game under nfl_sgp2.CONFIDENT gets four unbuilt
    tickets with the one reason; sgp-v1's nfl_sgp.build_tickets for v1's
    tests and audit (v1 is retired and builds no live ticket).

    Each leg also carries its price as posted (`american`), where it came
    from and, where there is none, why (`price_missing`); a TD leg also the
    best price and book, the books, when it was seen and the book-implied
    chance (`implied`, the margin left in). Every price is the books'
    consensus, not Stake's, so every one is flagged `est`, as is each
    ticket's est_payout. Each ticket says which rule built it (`version`);
    a v2 ticket also the bars it was built with (`confident`, `td_floor`),
    the pick it rode (`pick`, `pick_prob`) and whether its game cleared the
    bar (`confident_game`)."""
    m = market or {}
    legs = game_legs(game, market, td_prices, first)
    if version == sgp.VERSION:
        tickets, extra = sgp.build_tickets(legs), {}
    elif version == sgp2.VERSION:
        pick, p_pick = sgp2.pick_of(game["home"], game["away"], game.get("home_prob"))
        tickets = sgp2.build_tickets(legs, pick, p_pick)
        extra = {"confident": sgp2.CONFIDENT, "td_floor": sgp2.TD_FLOOR, "pick": pick, "pick_prob": p_pick,
                 "confident_game": sgp2._gate(pick, p_pick, sgp2.CONFIDENT, sgp2.TD_FLOOR) is None}
    else:
        raise ValueError(f"no live rule for tickets of {version!r}")
    for t in tickets:
        t.update(version=version, est=True, **extra)
        for leg in t["legs"]:
            leg.update(_leg_price(leg, game, m, td_prices))
    if version == sgp2.VERSION:
        _shadow_v3(tickets, legs, game, m, td_prices, extra)
    return tickets


def _shadow_v3(tickets, legs, game, m, td_prices, extra):
    """C1-02: v3's MEDIUM (nfl_sgp3) beside v2's, as `shadow_v3` on v2's
    MEDIUM, only where it differs - priced, flagged `shadow`, with its
    `shape` - so the stake box can take Stake's quote for both slips. It is
    logged and graded with the pick, never counted in v2's meters, and no
    live ticket is v3's until experiments/sgp3_medium_test.py decides."""
    v3 = sgp3.build_tickets(legs, extra.get("pick"), extra.get("pick_prob"))
    shadow = sgp3.medium_shadow(tickets, v3)
    medium = next((t for t in tickets if t["kind"] == "medium"), None)
    if shadow is None or medium is None or not medium["built"]:
        return
    shadow = dict(shadow, version=sgp3.VERSION, est=True, shadow=True, change=sgp3.change(medium, shadow),
                  shape=sgp3.shape(shadow) if shadow["built"] else None, **extra)
    for leg in shadow["legs"]:
        leg.update(_leg_price(leg, game, m, td_prices))
    medium["shadow_v3"] = shadow


def attach_td_prices(game, td_prices):
    """Every TD candidate of a game still to come (home_td, away_td and the
    whole lists) gets his anytime-TD `price` (nfl_odds.td_price of
    td_prices_for's match - or every number None and why), so the app shows
    the odds beside each scorer; it is logged with the pick."""
    for side in TD_LISTS:
        for p in game.get(side) or []:
            p["price"] = no.td_price(td_prices.get(p.get("gsis_id")))
    return game


def show_td_prices(game):
    """A game's TD lists as week.json shows them: a candidate logged before
    the lists kept a price says so (NO_TD_PRICE_LOGGED) - never a price
    found afterwards. New lists of new dicts: called after the log is saved,
    and the log is never changed."""
    for side in TD_LISTS:
        if game.get(side) and any("price" not in p for p in game[side]):
            game[side] = [p if "price" in p else dict(p, price=no.td_price({"missing": NO_TD_PRICE_LOGGED}))
                          for p in game[side]]
    return game


def _leg_price(leg, game, market, td_prices):
    """A ticket leg's price as posted, its source and why it is missing."""
    priced = leg["decimal"] is not None
    if leg["kind"] == "TD":
        p = td_prices.get(leg["gsis_id"]) or {"missing": no.TD_PRICE_MISSING["none"]}
        return {"american": p.get("price"), "price_source": "the-odds-api" if priced else None,
                "price_missing": None if priced else (p.get("missing") or NO_PRICE),
                "best_american": p.get("best_price"), "best_book": p.get("best_book"),
                "books": p.get("books"), "price_as_of": p.get("as_of"), "price_match": p.get("match"),
                "implied": 1.0 / leg["decimal"] if priced else None, "est": True}
    if leg["kind"] == "TOTAL":
        field, source = f"total_price_{leg['side'].lower()}", market.get("total_price_source")
    else:
        side = "home" if leg["team"] == game["home"] else "away"
        field, source = ((f"{side}_ml", market.get("source")) if leg["kind"] == "WIN" else
                         (f"spread_price_{side}", market.get("spread_price_source")))
    return {"american": market.get(field), "price_source": source if priced else None,
            "price_missing": None if priced else NO_PRICE, "est": True}


def _td_names(game, aliases):
    """[(gsis_id, names)] of every player listed for either team: the TD
    list's name and the roster's - what nfl_odds.td_prices_for matches."""
    return [(p["gsis_id"], [p.get("name"), *sorted(aliases.get(p["gsis_id"], ()))])
            for side in ("home", "away") for p in game.get(f"{side}_td_all") or []]


def _yards_names(game, projections, aliases):
    """[(gsis_id, names)] of every player we project receiving yards for:
    the names the game's lists give him and the roster's - what
    nfl_odds.yards_lines_for matches the books' names on."""
    listed = {}
    for side in ("home", "away"):
        for p in ((game.get(f"{side}_players") or {}).get("offense") or []) + (game.get(f"{side}_td_all") or []):
            if p.get("gsis_id") and p.get("name"):
                listed.setdefault(p["gsis_id"], set()).add(p["name"])
    return [(g, sorted(listed.get(g, set()) | set(aliases.get(g, ())))) for g, v in projections.items()
            if v is not None]


def _roster_names_by_id(rosters, season):
    """{gsis_id: the full names this season's weekly rosters give him}."""
    if rosters is None or not len(rosters):
        return {}
    r = rosters[(rosters["season"] == season)].dropna(subset=["gsis_id", "full_name"])
    out = {}
    for g, n in zip(r["gsis_id"], r["full_name"]):
        out.setdefault(g, set()).add(n)
    return out


def byes(slate, game_type):
    """Teams with no game in a regular-season week, as the week's header
    lists them."""
    if game_type != "REG":
        return []
    playing = set(slate["home"]) | set(slate["away"])
    return sorted(set(nd.TEAMS) - playing)


def _implied(game, market, home):
    """(this side's, the other side's) expected points: the market's total
    and spread when priced, else the model's own."""
    total, spread = (market or {}).get("total"), (market or {}).get("spread")
    if total is None or spread is None:
        total, spread = game.get("model_total"), game.get("model_spread")
    return ntd.implied_points(total, spread, home), ntd.implied_points(total, spread, not home)


def listed_out(injuries):
    """The gsis ids a side's injury report lists Out or Doubtful: who else
    is out, as the touchdown and yards models read it (nfl_vacated)."""
    return [i["gsis_id"] for i in injuries if i.get("gsis_id") and i.get("status") in nv.OUT_STATUSES]


def _who_plays(players, row, side, injuries, off, season, week):
    """({gsis: injury status}, ids not playing, the active roster or None)."""
    status = {i["gsis_id"]: i["status"].lower() for i in injuries if i.get("gsis_id")}
    exclude = {g for g, st in status.items() if st == "out"} | set(off)
    rows = _roster_now(players, row, side, season, week)
    roster = None if rows is None else list(rows["gsis_id"])
    return status, exclude, roster


def _roster_now(players, row, side, season, week):
    """The team's roster rows a player of this game is drawn from, or None
    when it has no roster on file this season: its latest weekly roster up
    to this week, the players active on it - and its game-day inactives
    too when that roster is from an earlier week, since last week's
    inactive says nothing about this one (as off_roster(); a team on a bye,
    or a run made before the new week's roster is out, would otherwise lose
    a starter coming back) - less anyone whose latest roster row this season
    is with another team only (traded or signed away since). Players listed
    Out or off the active roster are the caller's `exclude`."""
    r = players.rosters
    if not len(r):
        return None
    team = row[side]
    upto = r[(r["season"] == season) & (r["week"] <= week)].dropna(subset=["gsis_id"])
    mine = upto[upto["team"] == team]
    if not len(mine):
        return None
    last = mine["week"].max()
    latest = mine[mine["week"] == last]
    latest = latest[(latest["status"] == "ACT") | ((latest["status"] == "INA") & (last < week))]
    newest = upto[upto["week"] == upto.groupby("gsis_id")["week"].transform("max")]
    here = set(newest.loc[newest["team"] == team, "gsis_id"])
    return latest[latest["gsis_id"].isin(here)].drop_duplicates("gsis_id")


def _bettable(players, row, side, season, week):
    """[(gsis_id, name, position)]: the team's QBs, RBs, FBs, WRs and TEs
    who may play (_roster_now()) - the players a bettor can back to score.
    None when there is no roster on file."""
    rows = _roster_now(players, row, side, season, week)
    if rows is None:
        return None
    rows = rows[rows["position"].isin(ntd.POSITIONS)]
    return list(zip(rows["gsis_id"], rows["full_name"], rows["position"]))


def yardage(live, players, row, side, game, market, injuries, off, season, week, td_live=None, tags=None,
            returning=None):
    """Every likely player's projected (median) yards for a game still to
    come, if he plays: {gsis: {pass_yds, rush_yds, rec_yds}}, and the
    team's projected leaders - passer, rusher, receiver. Who else is out is
    read through `td_live`'s state (nfl_td.listed_for()); None reads no
    one out. `tags`: each player's own injury tag on the game's report
    (nfl_injury_tag.tags_for(), read by the rushing model); None reads no
    one listed. `returning`: the game's returning teammates
    (nfl_returning.returned(), read by the rushing model); None, no one."""
    home = side == "home"
    implied_for, implied_against = _implied(game, market, home)
    status, exclude, roster = _who_plays(players, row, side, injuries, off, season, week)
    starter = row[f"{side}_qb_used"] if isinstance(row[f"{side}_qb_used"], str) else None
    named = (game.get(f"{side}_qb") or {}).get("name")
    proj = nprops.project_team(live, row[side], implied_for, implied_against, home, exclude=exclude,
                               roster=roster, playoff=row["game_type"] != "REG", starter=starter,
                               starter_name=named,
                               listed=None if td_live is None else ntd.listed_for(
                                   td_live, row["game_id"], row[side], listed_out(injuries)),
                               tags=tags, returning=returning)
    by_id = {p["gsis_id"]: {k: p[k] for k in ("pass_yds", "rush_yds", "rec_yds")} for p in proj}
    leaders = {}
    for key, word in (("pass_yds", "passing"), ("rush_yds", "rushing"), ("rec_yds", "receiving")):
        best = max((p for p in proj if p[key] is not None), key=lambda p: p[key], default=None)
        if best is not None:
            leaders[word] = {"gsis_id": best["gsis_id"], "name": best["name"], "position": best["position"],
                             "yards": best[key], "status": status.get(best["gsis_id"], "active")}
    return by_id, leaders


def grade_yards(log, player_games, snaps=None):
    """Each logged yardage leader's actual yards and whether he went over
    his projection, once the box score and snap counts are in. A leader who
    took no snap is marked played=False and left out - the projection was
    IF HE PLAYS - rather than graded a zero-yard under."""
    if player_games is None or not len(player_games):
        return 0
    by_game = player_games.groupby("game_id")
    snap_index = _snap_index(snaps)
    cols = {"passing": "passing_yards", "rushing": "rushing_yards", "receiving": "receiving_yards"}
    graded = 0
    for gid, p in log["picks"].items():
        if not p.get("final") or p.get("yards_graded") or gid not in by_game.groups:
            continue
        box = by_game.get_group(gid).groupby("player_id")[list(cols.values())].sum(min_count=1)
        leaders = [l for side in ("home_leaders", "away_leaders") for l in (p.get(side) or {}).values()]
        if any(l.get("gsis_id") not in box.index and _played(snap_index, gid, l) is None for l in leaders):
            continue                  # no box line and no snap counts yet: wait
        for side in ("home_leaders", "away_leaders"):
            for stat, leader in (p.get(side) or {}).items():
                if leader.get("gsis_id") in box.index:
                    actual = box.loc[leader["gsis_id"], cols[stat]]
                    actual = 0.0 if actual != actual else float(actual)
                elif _played(snap_index, gid, leader):
                    actual = 0.0
                else:
                    leader["played"], leader["actual"], leader["over"] = False, None, None
                    continue
                leader["actual"] = actual
                leader["over"] = None if actual == leader["yards"] else actual > leader["yards"]
        p["yards_graded"] = True
        graded += 1
    return graded


def _roster_names(players, season, teams):
    """Full names of everyone on either team's latest weekly roster (active,
    reserve or inactive) - the names news is matched against."""
    r = players.rosters
    if not len(r):
        return set()
    r = r[(r["season"] == season) & r["team"].isin(teams) & r["status"].isin(["ACT", "RES", "INA"])]
    if not len(r):
        return set()
    latest = r[r["week"] == r["week"].max()]
    return {n for n in latest["full_name"].dropna() if len(n.split()) >= 2}


def _qb_names(games):
    names = {}
    for side in ("home", "away"):
        ids, ns = games[f"{side}_qb_id"], games[f"{side}_qb"]
        for i, n in zip(ids, ns):
            if isinstance(i, str) and isinstance(n, str):
                names[i] = n
    return names


def teams_payload(games, state, qb_names, now, season, players=None):
    order = sorted(nd.TEAMS, key=lambda t: -state["elo"].get(t, 0))
    teams = []
    for rank, code in enumerate(order, 1):
        f = nform.form(games, code, now, season)
        entry = nx.team_entry(code, state, f["record"], rank, qb_names)
        entry["last5"] = f["last5"]
        if players is not None:
            kp = nplayers.key_players(players, code, season, now)
            entry["key_players"] = {grp: [{k: p[k] for k in ("name", "position", "value", "line", "rank")}
                                          for p in kp[grp]] for grp in ("offense", "defense")}
        teams.append(entry)
    return {"season": season, "teams": teams, "as_of": stamp(now),
            "elo_scale": {"hfa": nm.ELO.hfa, "points_per_elo": nm.ELO.points_per_elo}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-sync", action="store_true")
    args = parser.parse_args(argv)
    print("YourNFL weekly run")
    games = run(sync=not args.no_sync)
    # The phone's offline copy carries the data inside it, so it is stale the
    # moment the data files change - rebuilt here, after them, every run.
    import nfl_standalone
    nfl_standalone.build()
    for g in games:
        if g.get("pick"):
            print(f"   {g['away']:>3} @ {g['home']:<3}  {g['pick']:<3} {g['pick_prob']*100:5.1f}%  "
                  f"{g.get('tier') or '':8s} {g['status']}")
        else:
            print(f"   {g['away']:>3} @ {g['home']:<3}  -- {g['status']}")


if __name__ == "__main__":
    main()
