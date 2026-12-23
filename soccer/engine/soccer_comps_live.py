"""The European cups and ESPN's other leagues on the app (soccer_comps): each
predict run brings their results up to date from ESPN's free scoreboard,
rates every match with the cross-league Elo (soccer_elo), logs the matches
still to play before they kick off, grades them on the score at 90 minutes,
and adds them to matches.json and performance.json beside the leagues
football-data.co.uk prices - never changing those leagues' own numbers.

WHAT A CARD SHOWS is what experiments/comps_test.py measured, read from its
result file (comps_test.json) - never typed here:
  passed (the model beat the competition's own base rates and the plain home
    edge in log loss in both of its periods): the model alone's pick, said
    so, with its own record;
  failed, or not measured yet: "No pick until the price is posted" and the
    reason with the test's numbers. Where ESPN's scoreboard carries a book's
    price for the match (one book, est.: not measured in this competition)
    the pick is that price's favourite with the bookmaker's cut removed, as
    the app does for a league whose model alone did not pass; with no price,
    no pick.
  Never a goals or scores number: the Elo prices no goals (rule c).

THE LOG (soccer/data/comps_log.json): every match to play, logged with its
chances before kickoff (pick or none - kept to measure later), frozen at
kickoff, graded on ESPN's score at 90 minutes - a match decided in extra time
with no reading of the 90 minutes is void, said so; one postponed stays
pending, and is void three weeks after its kickoff with no result.

ESPN's prices seen on the way are kept in the shared odds history
(soccer_feed.keep_prices, kind "espn"), as the feeds keep the leagues'.

Never fails the run: soccer_predict calls add() inside a try, and a failure
leaves the files as soccer_predict wrote them, said in its log.
"""
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import espn_history as eh
import soccer_comps as sc
import soccer_data as sd
import soccer_elo as se

HERE = Path(__file__).resolve().parent
RESULT = HERE / "experiments" / "comps_test.json"
LOG = sd.DATA / "comps_log.json"
AHEAD = timedelta(days=10)          # soccer_predict's: how far ahead the app shows fixtures
BEHIND = timedelta(days=4)          # and how far back its results
CURRENT_DAYS = 45                   # rule (a): a result this recent, or a fixture posted
VOID_AFTER = timedelta(days=21)     # a postponed match with no result this long after its kickoff
REFRESH_BUDGET_S = 180              # a predict run's ESPN time for these competitions
# Until the registered test has chosen (its result file), the walk uses the
# dry run's candidate - and nothing is picked by the model alone.
DEFAULT_PARAMS = (10.0, -100.0)
WAITS = "No pick until the price is posted"
NUMBERS = ["btts", "o15", "o25", "o35", "exact"]


def _stamp(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ") if t is not None and not pd.isna(t) else None


def _ts(x):
    t = pd.Timestamp(x)
    return t.tz_convert(None) if t.tzinfo is not None else t


# ------------------------------------------------------------------ the test

def verdicts(path=RESULT):
    """{code: {"pass", "why", "dev", "confirm", "periods"}} from the
    registered test's result file; every competition it has not judged (or
    no file yet): pass None, why "not measured yet"."""
    data = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    out = {}
    for c in sc.COMPS:
        v = (data.get("cups") or {}).get(c) or (data.get("leagues") or {}).get(c)
        if not v:
            out[c] = {"pass": None, "why": "not measured yet: its pre-registered test (experiments/comps_test.py) "
                                           "has not been run on it"}
            continue
        ver = v.get("verdict") or {}
        out[c] = {"pass": bool(ver.get("pass")), "why": ver.get("why"), "dev": v.get("dev"),
                  "confirm": v.get("confirm"), "periods": v.get("periods"),
                  "seasons_on_file": v.get("seasons_on_file")}
    chosen = data.get("chosen") or {}
    params = (float(chosen["k_league"]), float(chosen["unknown_l"])) if chosen else DEFAULT_PARAMS
    return out, params, bool(data)


def reason(code, v):
    """Why a competition has no pick by the model alone, with the test's numbers."""
    name = sc.COMPS[code].name
    if v.get("pass") is None:
        return f"{WAITS}: the model alone has not been measured in the {name} yet."
    dev, conf = v.get("dev") or {}, v.get("confirm") or {}
    if not dev.get("matches") or not conf.get("matches"):
        return f"{WAITS}: {v.get('why') or 'not enough history to measure'}."
    sp = lambda p: f"{p['seasons'][0]}-{p['seasons'][1]}" if p.get("seasons") else "?"  # noqa: E731
    part = lambda p, k: f"{p[k]:.4f}"  # noqa: E731
    return (f"{WAITS}: in the {name} the model alone did not beat both the competition's own rates and the plain "
            f"home edge in both of its periods (log loss {sp(dev)}: model {part(dev, 'model')}, own rates "
            f"{part(dev, 'base')}, home edge {part(dev, 'home')}; {sp(conf)}: {part(conf, 'model')}, "
            f"{part(conf, 'base')}, {part(conf, 'home')}; lower is better).")


# ------------------------------------------------------------------ ESPN

def refresh(today, log=print, fetch=None, root=sc.DATA, ahead=AHEAD, budget_s=REFRESH_BUDGET_S,
            prices_root=None, pause=eh.PAUSE):
    """Bring every competition's history up to date (espn_history.sync,
    which goes on where it stopped) and ask ESPN for the days ahead of the
    ones with a season in play, keeping any book price seen. Never raises."""
    import time
    fetch = fetch or eh.get
    try:
        eh.sync(only=[m.slug for m in sc.COMPS.values()], budget_s=budget_s, fetch=fetch, log=log, root=root,
                today=today, pause=pause)
    except Exception as err:                       # noqa: BLE001 - the history on file is used
        log(f"   comps: history sync failed ({err.__class__.__name__}: {err})")
    idx = eh.load_index(root / "index.json")
    seen_at = eh.stamp(eh.now_utc())
    prices = []
    for code, m in sc.COMPS.items():
        seasons = idx.get(m.slug) or {}
        live = [v for k, v in seasons.items() if str(k).isdigit() and not v.get("complete")]
        if not live:
            continue                               # no season in play on file
        if all(v.get("route") == "teams" for v in live):
            continue                               # the clubs' schedules list the fixtures ahead already
        by_season = defaultdict(dict)
        for n in range(0, ahead.days + 1):
            day = (today + timedelta(days=n)).isoformat()
            try:
                status, body = eh.board(m.slug, day, fetch)
            except Exception as err:               # noqa: BLE001
                status, body = f"{err.__class__.__name__}", None
            time.sleep(pause)
            if body is None:
                continue
            for e in body.get("events") or []:
                r = eh.parse_event(e, m.slug, seen_at)
                if r and r.get("season"):
                    by_season[int(r["season"])][r["event_id"]] = r
                    prices += _prices(e, r, code, seen_at)
        for year, rows in by_season.items():
            eh._merge_write(rows, m.slug, year, root)
    if prices:
        import soccer_feed as sfeed
        kept = sfeed.keep_prices(prices, root=prices_root, log=log)
        log(f"   comps: {kept} ESPN prices kept")
    import os
    if os.environ.get("COMP_ODDS") == "true":
        try:
            n = odds_api(today, log=log, fetch=fetch, root=root, prices_root=prices_root)
            log(f"   comps: The Odds API asked for {n} competitions ({n} credits)")
        except Exception as err:                   # noqa: BLE001
            log(f"   comps: The Odds API: {err.__class__.__name__}")


# PAID - The Odds API: only when the run was dispatched with comp_odds (the
# dispatcher's SOCCER_COMP_ODDS switch, OFF: the owner's go-ahead). One
# region, the home/draw/away market: 1 credit per competition asked.
ODDS_URL = ("https://api.the-odds-api.com/v4/sports/{key}/odds"
            "?regions=uk&markets=h2h&oddsFormat=decimal&apiKey={api}")


def odds_api(today, log=print, fetch=None, root=sc.DATA, api_key=None, prices_root=None, ahead=AHEAD):
    """Ask The Odds API for each competition with an Odds API key and a
    fixture on file within `ahead`; keep every answer (shared odds history,
    kind "odds-api-comps") and put each event's average price on its ESPN
    row - matched by kickoff (within three hours) and both clubs' names as
    soccer_comps normalises them, never by a guess: the rest are listed in
    the log. Returns the credits asked for. Never raises; never prints the
    key."""
    import os
    import odds_history
    api_key = api_key or os.environ.get("ODDS_API_KEY")
    if not api_key:
        log("   comps: comp_odds asked but no ODDS_API_KEY: no prices fetched")
        return 0
    fetch = fetch or eh.get
    seen_at = eh.stamp(eh.now_utc())
    lo, hi = pd.Timestamp(today), pd.Timestamp(today) + ahead + timedelta(days=1)
    rows = sc.load_history(root=root)
    asked = 0
    for code, m in sc.COMPS.items():
        if not m.odds_key:
            continue
        mine = [r for r in rows if r["comp"] == code and r.get("state") == "pre" and lo <= _ts(r["kickoff_utc"]) < hi]
        if not mine:
            continue
        try:
            status, body = fetch(ODDS_URL.format(key=m.odds_key, api=api_key))
        except Exception as err:                   # noqa: BLE001
            log(f"   comps: {code} prices: {err.__class__.__name__}")
            continue
        asked += 1
        if status != 200:
            log(f"   comps: {code} prices: HTTP {status}")
            continue
        try:
            events = json.loads(body)
        except ValueError:
            log(f"   comps: {code} prices: unreadable")
            continue
        season = int(mine[0]["season"])
        odds_history.append(prices_root or (sd.DATA / "odds_history"), season, "odds-api-comps",
                            odds_history.LINE_FIELDS + ("league",),
                            [dict(x, league=code) for x in odds_history.line_rows(events, seen_at)], seen_at)
        by_season, unmatched = defaultdict(dict), []
        for ev in events or []:
            r = _match(ev, mine)
            avg = _average(ev)
            if r is None or avg is None:
                unmatched.append(f"{ev.get('home_team')} v {ev.get('away_team')}")
                continue
            n, oh, od, oa = avg
            by_season[int(r["season"])][r["event_id"]] = {k: r.get(k) for k in eh.COLUMNS} | {
                "book": f"The Odds API ({n} books' average)", "odds_h": round(oh, 3), "odds_d": round(od, 3),
                "odds_a": round(oa, 3), "seen_at": seen_at}
        for year, got in by_season.items():
            eh._merge_write(got, m.slug, year, root)
        log(f"   comps: {code} prices: {sum(len(v) for v in by_season.values())} matched"
            + (f"; not matched to ESPN (no price shown): {unmatched}" if unmatched else ""))
    return asked


def _match(ev, rows):
    try:
        t = _ts(ev.get("commence_time"))
    except (TypeError, ValueError):
        return None
    h, a = sc._norm(ev.get("home_team")), sc._norm(ev.get("away_team"))
    hits = [r for r in rows if abs((_ts(r["kickoff_utc"]) - t).total_seconds()) <= 3 * 3600
            and sc._norm(r.get("home")) == h and sc._norm(r.get("away")) == a]
    return hits[0] if len(hits) == 1 else None


def _average(ev):
    """(books, home, draw, away): the books' mean decimal price, or None."""
    home, away = ev.get("home_team"), ev.get("away_team")
    got = []
    for b in ev.get("bookmakers") or []:
        for mk in b.get("markets") or []:
            if mk.get("key") != "h2h":
                continue
            o = {x.get("name"): x.get("price") for x in mk.get("outcomes") or []}
            if all(isinstance(o.get(k), (int, float)) and o.get(k) > 1 for k in (home, "Draw", away)):
                got.append((o[home], o["Draw"], o[away]))
    if not got:
        return None
    return (len(got),) + tuple(float(np.mean([g[i] for g in got])) for i in range(3))


def _prices(e, r, code, seen_at):
    """The feed's price rows (soccer_feed.PRICE_FIELDS) of one event still to play."""
    import soccer_feed as sfeed
    if r.get("state") != "pre":
        return []
    comp = (e.get("competitions") or [{}])[0]
    return [dict(q, seen_at=seen_at, league=code, season=int(r["season"]), source_id=r["event_id"],
                 kickoff=r["kickoff_utc"], time_confirmed=True, home=r["home"], away=r["away"])
            for q in sfeed.espn_prices(comp)]


# ------------------------------------------------------------------ the chances

def rate(matches, rows, params):
    """Every ESPN row with its rating gap, home flag and the model's
    chances: the walk over everything on file (a fixture is rated from the
    ratings at the start of its day and moves nothing), the mapping fitted
    on the completed main-stage matches before today - the cups' together,
    each league its own."""
    games = sc.all_games(matches, rows, sc.club_map())
    res, _ = se.walk(games, *params)
    g = games.join(res)
    g = g[g["comp"].notna()].copy()
    g["x"] = (g["t_home"] - g["t_away"]) / 100.0
    g["h"] = (~g["neutral"].astype(bool)).astype(float)
    g["main"] = g["main"].astype(bool)
    for c in ("p_h", "p_d", "p_a"):
        g[c] = np.nan
    pools = []
    for c in sc.COMPS:
        if sc.pool_of(c) not in pools:
            pools.append(sc.pool_of(c))
    for pool in pools:
        mine = g["comp"].isin(pool)
        tr = g[mine & g["main"] & g["y"].notna()]
        if len(tr) < 200:
            continue
        p = se.ordered_probs(se.fit_ordered(tr["x"], tr["h"], tr["y"].astype(int)), g.loc[mine, "x"], g.loc[mine, "h"])
        g.loc[mine, ["p_h", "p_d", "p_a"]] = p
    return g


def market_of(r):
    """The book's chances with its cut removed, or None."""
    try:
        o = [float(r.get(k)) for k in ("odds_h", "odds_d", "odds_a")]
    except (TypeError, ValueError):
        return None
    if not all(x > 1 for x in o):
        return None
    inv = [1 / x for x in o]
    s = sum(inv)
    return {"p_h": inv[0] / s, "p_d": inv[1] / s, "p_a": inv[2] / s}


# ------------------------------------------------------------------ the cards

def chip(r, side, ids):
    """{name, code, bg, fg}: a football-data.co.uk club's own badge where the
    club table maps it, else ESPN's name and abbreviation."""
    import soccer_teams as st
    tid = r[f"{side}_id"]
    key = ids.get(str(tid))
    if key:
        d = st.display(key.split("|", 1)[1])
        return dict(d, name=r.get(side) or d["name"])
    abbr = str(r.get(f"{side}_abbr") or "").upper()[:4]
    import soccer_teams as st2
    return {"name": r.get(side) or str(tid), "code": abbr or st2.code_candidates(r.get(side) or "?")[0],
            "bg": st2.NEUTRAL[0], "fg": st2.NEUTRAL[1]}


class Form:
    """Each club's last results before a day: football-data.co.uk's (a club
    the table maps) and ESPN's of these competitions, newest first."""

    def __init__(self, matches, rows, ids):
        self.by = defaultdict(list)
        done = matches[matches["result"].notna()] if "result" in matches else matches.iloc[:0]
        country = done["league"].map({c: m.country for c, m in sd.ALL_LEAGUES.items()})
        for (lg, day, h, a, hg, ag, ctry) in zip(done["league"], done["date"].astype(str), done["home"], done["away"],
                                                 done["hg"], done["ag"], country):
            if pd.isna(hg) or pd.isna(ag):
                continue
            ln = sd.ALL_LEAGUES[lg].name
            self.by[f"{ctry}|{h}"].append((day[:10], int(hg), int(ag), True, a, lg, ln))
            self.by[f"{ctry}|{a}"].append((day[:10], int(ag), int(hg), False, h, lg, ln))
        for r in rows:
            s = sc.result90(r) or sc.final_score(r)
            if s is None:
                continue
            day = sc.uk_day(r["kickoff_utc"])
            ln = sc.COMPS[r["comp"]].name
            hk = ids.get(r["home_id"]) or sc.espn_key(r["home_id"])
            ak = ids.get(r["away_id"]) or sc.espn_key(r["away_id"])
            self.by[hk].append((day, s[0], s[1], True, r.get("away"), r["comp"], ln))
            self.by[ak].append((day, s[1], s[0], False, r.get("home"), r["comp"], ln))
        for v in self.by.values():
            v.sort(key=lambda x: x[0], reverse=True)

    def last(self, key, before, n=5):
        out = []
        for day, gf, ga, home, opp, lg, ln in self.by.get(key, []):
            if day >= before:
                continue
            out.append({"date": day, "gf": gf, "ga": ga, "home": home, "opponent": opp, "opponent_name": opp,
                        "league": lg, "league_name": ln, "result": "W" if gf > ga else "D" if gf == ga else "L"})
            if len(out) == n:
                break
        return out


def entry(r, g, code, v, ids, form=None):
    """One match still to play, in soccer_predict.match_entry's shape."""
    model = None if g is None or pd.isna(g.get("p_h")) else {"p_h": float(g["p_h"]), "p_d": float(g["p_d"]),
                                                               "p_a": float(g["p_a"])}
    market = market_of(r)
    passed = v.get("pass") is True
    if market:
        probs, basis = market, "raw"
    elif passed and model:
        probs, basis = model, "model"
    else:
        probs, basis = None, "unpriced"
    pick = max(("H", "D", "A"), key=lambda k: probs[{"H": "p_h", "D": "p_d", "A": "p_a"}[k]]) if probs else None
    # No pick, no chances on the card's face (as soccer_predict's no-pick
    # matches): the model's own stay under "Model alone".
    shown = probs
    e = {
        "match_id": f"{code}-{r['event_id']}", "event_id": r["event_id"], "league": code,
        "season": int(r["season"]), "kickoff": _stamp(_ts(r["kickoff_utc"])),
        "home": chip(r, "home", ids), "away": chip(r, "away", ids),
        "p_h": shown and shown["p_h"], "p_d": shown and shown["p_d"], "p_a": shown and shown["p_a"],
        "pick": pick, "pick_prob": probs[{"H": "p_h", "D": "p_d", "A": "p_a"}[pick]] if pick else None,
        "model": model, "market": market,
        "prices": {"avg": {"h": _f(r.get("odds_h")), "d": _f(r.get("odds_d")), "a": _f(r.get("odds_a")),
                           "o25": None, "u25": None},
                   "best": {"h": None, "d": None, "a": None, "o25": None, "u25": None}} if market else None,
        "price_source": f"ESPN ({r.get('book')}, est.)" if market else None,
        "prices_at": r.get("seen_at") if market else None,
        "basis": basis, "price_kind": "pre" if market else None, "price_status": "posted" if market else "none",
        "p_o25": None, "model_o25": None, "market_o25": None,
        "status": "upcoming", "time_confirmed": True, "freeze_at": _stamp(_ts(r["kickoff_utc"])),
        "fixture_source": "ESPN", "phase_name": r.get("phase") or None,
        "comp_kind": sc.COMPS[code].kind,
    }
    if form is not None:
        day = sc.uk_day(r["kickoff_utc"])
        e["home_form"] = form.last(ids.get(r["home_id"]) or sc.espn_key(r["home_id"]), day)
        e["away_form"] = form.last(ids.get(r["away_id"]) or sc.espn_key(r["away_id"]), day)
    if not pick:
        e["no_pick_reason"] = reason(code, v)
    elif basis == "raw":
        e["pick_note"] = (f"one book's price on ESPN ({r.get('book')}), with its cut removed - est.: no price "
                          f"was ever measured in the {sc.COMPS[code].name}")
    return e


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


LOGGED = ("match_id", "event_id", "league", "season", "kickoff", "home", "away", "p_h", "p_d", "p_a", "pick",
          "pick_prob", "model", "market", "prices", "price_source", "prices_at", "basis", "price_kind",
          "freeze_at", "phase_name", "comp_kind")


def load_log(path=LOG):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {"picks": {}}


def save_log(log, path=LOG):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(log, indent=0, sort_keys=True, allow_nan=False) + "\n")


def log_entries(log, entries, now):
    """Log (or update) each match still to play; a match that has kicked
    off is frozen - never replaced. Returns how many were logged."""
    n = 0
    for e in entries:
        old = log["picks"].get(e["match_id"])
        if pd.Timestamp(e["freeze_at"]).tz_localize(None) <= now:
            continue
        if old and old.get("final"):
            continue
        rec = {k: e.get(k) for k in LOGGED}
        rec["first_logged"] = (old or {}).get("first_logged") or _stamp(now)
        rec["last_logged"] = _stamp(now)
        log["picks"][e["match_id"]] = rec
        n += 1
    return n


def grade(log, rows, now):
    """Grade every logged match against ESPN's score at 90 minutes."""
    by_id = {r["event_id"]: r for r in rows}
    n = 0
    for p in log["picks"].values():
        if p.get("final") or p.get("void"):
            continue
        r = by_id.get(p["event_id"])
        if r is None:
            continue
        s90, fin = sc.result90(r), sc.final_score(r)
        if s90 is not None:
            res = "H" if s90[0] > s90[1] else "D" if s90[0] == s90[1] else "A"
            p["final"] = {"result": res, "hg": s90[0], "ag": s90[1], "at": _stamp(now)}
            p["correct"] = (p["pick"] == res) if p.get("pick") else None
            n += 1
        elif fin is not None:
            p["void"] = "decided after extra time: ESPN gives no score at 90 minutes, so it is not graded"
            p["final"] = {"result": None, "hg": fin[0], "ag": fin[1], "at": _stamp(now)}
        elif r.get("kickoff_utc") and _ts(r["kickoff_utc"]) != _ts(p["kickoff"]) and r.get("state") == "pre":
            p["moved_to"] = _stamp(_ts(r["kickoff_utc"]))
        elif _ts(p["kickoff"]) + VOID_AFTER < now:
            p["void"] = f"no result {VOID_AFTER.days} days after its kickoff ({r.get('status') or 'no status'})"
    return n


def record(log, codes):
    """track_record-shaped counts per competition: settled, correct,
    pending; the logged matches with no pick are counted apart."""
    out = {}
    for c in codes:
        ps = [p for p in log["picks"].values() if p["league"] == c and not p.get("void")]
        picked = [p for p in ps if p.get("pick")]
        settled = [p for p in picked if p.get("final")]
        out[c] = {"settled": len(settled), "correct": sum(1 for p in settled if p.get("correct")),
                  "pending": len(picked) - len(settled), "provisional": 0, "corrected": 0,
                  "logged_no_pick": len(ps) - len(picked),
                  "by_basis": dict(Counter(p.get("basis") for p in settled))}
    return out


def logged_card(p, r, form=None, ids=None):
    """A logged match that has kicked off: as logged, with its result (and
    each club's last five before its day, where `form` is given)."""
    e = {k: p.get(k) for k in LOGGED}
    if form is not None and r is not None:
        day = sc.uk_day(r["kickoff_utc"])
        e["home_form"] = form.last((ids or {}).get(r["home_id"]) or sc.espn_key(r["home_id"]), day)
        e["away_form"] = form.last((ids or {}).get(r["away_id"]) or sc.espn_key(r["away_id"]), day)
    e["logged_at"] = p.get("last_logged")
    e["locked"] = True
    fin = p.get("final")
    if fin and fin.get("hg") is not None:
        e["status"] = "final"
        e["score"] = {"home": fin["hg"], "away": fin["ag"]}
        e["correct"] = p.get("correct")
    else:
        e["status"] = "upcoming"
    if p.get("void"):
        e["void"] = p["void"]
    if not e.get("pick") and not e.get("no_pick_reason"):
        e["no_pick_reason"] = p.get("no_pick_reason")
    return e


# ------------------------------------------------------------------ the app

def in_play(rows, now, errors=None):
    """Rule (a) per competition: {code: (in the app, why not)}."""
    out = {}
    last = {}
    ahead = {}
    for r in rows:
        k = _ts(r["kickoff_utc"])
        if sc.final_score(r) is not None:
            last[r["comp"]] = max(last.get(r["comp"], k), k)
        elif r.get("state") == "pre" and k > now:
            ahead[r["comp"]] = True
    for c in sc.COMPS:
        if ahead.get(c) or (c in last and (now - last[c]).days <= CURRENT_DAYS):
            out[c] = (True, None)
        elif c in last:
            out[c] = (False, f"Not in the app: no current season on ESPN's scoreboard - its newest result is "
                             f"{last[c].date().isoformat()} and no fixture is posted. It comes in by the same rule "
                             f"when its season starts.")
        else:
            err = (errors or {}).get(sc.COMPS[c].slug)
            out[c] = (False, "Not in the app: no history of it on file - ESPN's scoreboard "
                             + (f"answered {err}" if err else "has given no season of it") + " (espn_history.py).")
    return out


def caveats(code, v, measured_any):
    """The competition's caveats: how it is rated, what was measured, and
    what is never shown."""
    m = sc.COMPS[code]
    out = []
    if m.kind == "cup":
        out.append("Rated by a cross-league Elo: every football-data.co.uk league result since 2005-06, ESPN's "
                   "results of the leagues it carries, and ESPN's results of the cups, in which the leagues meet. "
                   "A club from a country whose league is not on file is rated on its cup matches alone.")
        out.append("Judged on the score at 90 minutes; a tie decided in extra time is graded on its 90 "
                   "minutes where ESPN's scoring plays give them, else void.")
    else:
        out.append(f"Rated by an Elo on the {m.name}'s own results from ESPN's scoreboard; "
                   "football-data.co.uk has no file for it, so no shots, no closing price and no table of its own "
                   "in this app.")
    out.append("No goals or scores number (both teams to score, over/under, likeliest score): the Elo prices "
               "no goals, so none was measured and none is shown.")
    if v.get("pass") is not True:
        out.append(reason(code, v) if measured_any else
                   f"{WAITS}: its pre-registered test has not been run yet.")
    else:
        out.append("No price on file was ever measured here: the pick is the model alone's.")
    if m.odds_key:
        out.append("The Odds API's prices for it are switched off (they cost credits: the owner's go-ahead); "
                   "a price ESPN's scoreboard shows is one book's, marked est.")
    else:
        out.append("No price source for it: a price ESPN's scoreboard shows is one book's, marked est.")
    return out


def lead(code, v):
    m = sc.COMPS[code]
    if v.get("pass") is True:
        c = v["confirm"]
        return (f"The pick is the model alone's: across {c['seasons'][0]}-{c['seasons'][1]} "
                f"({c['matches']:,} matches) it picked {c['acc_model']:.1%} of results, the most common result "
                f"{c['acc_base']:.1%}.")
    if v.get("pass") is None:
        return f"{WAITS}: the model alone has not been measured in the {m.name} yet, and no price for it is on file."
    return f"{WAITS}: the model alone did not earn a pick in the {m.name} (its caveats give the numbers)."


def league_payload(code, v, measured_any, season, through):
    m = sc.COMPS[code]
    per = v.get("periods") or {}
    if not per and v.get("dev"):
        per = {"dev": v["dev"].get("seasons"), "confirm": v["confirm"].get("seasons")}
    return {
        "name": m.name, "label": m.name, "short": m.short, "country": m.country, "group": m.group,
        "in_app": True, "calendar": m.calendar, "tier": 1, "season": season,
        "season_label": f"{season}-{(season + 1) % 100:02d} season" if m.calendar == "aug-may" else f"{season} season",
        "caveats": caveats(code, v, measured_any), "lead": lead(code, v),
        "model_alone": v.get("pass") is True, "pick": "model" if v.get("pass") is True else "none",
        "coverage": {"espn": m.slug, "fixturedownload": None, "none_because": None},
        "coverage_caveat": "ESPN's scoreboard is the only source: its kickoff times, its results - no second "
                           "source confirms them.",
        "feeds": ["ESPN"], "numbers": {"market": None, "model": []},
        "withheld": {"market": list(NUMBERS), "model": list(NUMBERS)},
        "periods": per or None, "results_through": through, "model_through": through,
        "rated_by": "elo",
    }


def backtest_row(code, v):
    m = sc.COMPS[code]
    row = {"code": code, "name": m.name, "label": m.name, "short": m.short, "country": m.country,
           "group": m.group, "in_app": True, "price": None, "rated_by": "elo"}
    if not v.get("dev") or not v.get("confirm") or not v["dev"].get("matches"):
        row["not_measured"] = v.get("why") or "not measured yet"
        return row
    def one(p):
        return {"matches": p["matches"], "seasons": p["seasons"], "model_log_loss": p["model"],
                "base_log_loss": p["base"], "home_log_loss": p["home"], "model_accuracy": p["acc_model"],
                "accuracy": p["acc_model"] if v.get("pass") else None,
                "log_loss": p["model"] if v.get("pass") else None,
                "market_accuracy": None, "market_log_loss": None}
    row["dev"], row["confirm"] = one(v["dev"]), one(v["confirm"])
    row["periods"] = {"dev": v["dev"]["seasons"], "confirm": v["confirm"]["seasons"]}
    row.update({k: row["confirm"][k] for k in ("matches", "accuracy", "log_loss", "market_accuracy",
                                                 "market_log_loss")})
    row["verdict"] = "passed" if v.get("pass") else "failed"
    return row


def add(out_dir, now, matches=None, refresh_first=False, log=print, log_path=LOG, result_path=RESULT,
        root=sc.DATA, fetch=None):
    """soccer_predict's last step: the competitions into matches.json and
    performance.json in `out_dir` (both already written)."""
    now = _ts(now)
    if refresh_first:
        refresh(now.date(), log=log, fetch=fetch, root=root)
    rows = sc.load_history(root=root)
    if not rows:
        log("   comps: no ESPN history on file: none added")
        return {}
    ver, params, measured_any = verdicts(result_path)
    matches = matches if matches is not None else sd.load_matches(leagues="all")
    g = rate(matches, rows, params)
    gi = {str(e): i for i, e in zip(g.index, g["event_id"])}
    ids = sc.club_map()
    play = in_play(rows, now, eh.load_index(root / "index.json").get("_errors"))
    codes = [c for c in sc.COMPS if play[c][0]]
    hist = load_log(log_path)
    form = Form(matches, rows, ids)
    upcoming = []
    for r in rows:
        if r["comp"] in codes and r.get("state") == "pre" and now < _ts(r["kickoff_utc"]) <= now + AHEAD:
            i = gi.get(str(r["event_id"]))
            upcoming.append(entry(r, g.loc[i] if i is not None else None, r["comp"], ver[r["comp"]], ids, form))
    logged = log_entries(hist, upcoming, now)
    graded = grade(hist, rows, now)
    by_id = {r["event_id"]: r for r in rows}
    listed = {e["match_id"] for e in upcoming}
    kicked = [logged_card(p, by_id.get(p["event_id"]), form, ids) for p in hist["picks"].values()
              if p["match_id"] not in listed and p["league"] in codes
              and now - BEHIND <= _ts(p["kickoff"]) <= now and not p.get("void")]
    for e in kicked:
        if not e.get("pick") and not e.get("no_pick_reason"):
            e["no_pick_reason"] = reason(e["league"], ver[e["league"]])
    shown = {p["event_id"] for p in hist["picks"].values()}
    results = []
    for r in rows:
        if r["comp"] not in codes or r["event_id"] in shown:
            continue
        s = sc.result90(r) or sc.final_score(r)
        k = _ts(r["kickoff_utc"])
        if s is None or not now - BEHIND <= k <= now:
            continue
        results.append({"match_id": f"{r['comp']}-{r['event_id']}", "league": r["comp"], "date": sc.uk_day(r["kickoff_utc"]),
                        "kickoff": _stamp(k), "home": chip(r, "home", ids), "away": chip(r, "away", ids),
                        "hg": s[0], "ag": s[1], "provisional": False, "source": "ESPN"})
    save_log(hist, log_path)
    through = {}
    season = {}
    for r in rows:
        if sc.final_score(r) is not None:
            through[r["comp"]] = max(through.get(r["comp"], ""), sc.uk_day(r["kickoff_utc"]))
        if r.get("season"):
            season[r["comp"]] = max(season.get(r["comp"], 0), int(r["season"]))
    _merge_matches(Path(out_dir) / "matches.json", codes, ver, measured_any, season, through, upcoming + kicked,
                   results, play)
    _merge_performance(Path(out_dir) / "performance.json", codes, ver, record(hist, codes))
    log(f"   comps: {len(codes)} in the app ({' '.join(codes) or 'none'}); {len(upcoming)} to play "
        f"({sum(1 for e in upcoming if e['pick'])} picked), {logged} logged, {graded} graded, "
        f"{len(kicked)} kicked off or over, {len(results)} results")
    return {"codes": codes, "upcoming": len(upcoming), "logged": logged, "graded": graded}


COMPS_NOTE = " Beyond football-data.co.uk's leagues (the European cups, the Copa Libertadores and the leagues " \
             "rated from ESPN's results)"


def _names(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _merge_matches(path, codes, ver, measured_any, season, through, cards, results, play):
    d = json.loads(path.read_text())
    for c in codes:
        d["leagues"][c] = league_payload(c, ver[c], measured_any, season.get(c), through.get(c))
    d["league_order"] = [c for c in d.get("league_order", []) if c not in sc.COMPS] + codes
    groups = d.setdefault("groups", {})
    for g in sc.GROUPS:
        mine = [c for c in codes if sc.COMPS[c].group == g]
        if mine:
            groups[g] = {"codes": mine, "name": sc.GROUP_NAMES[g],
                         "scores_caveat": "No goals or scores number in this group: the Elo that rates it prices "
                                          "no goals."}
        else:
            groups.pop(g, None)
    # The model caveat on top of the matches says every pick is its league's
    # market price: true of football-data.co.uk's leagues, not of these.
    cav = d.setdefault("caveats", {})
    if cav.get("model") or codes:
        cav["model"] = (cav.get("model") or "").split(COMPS_NOTE)[0].rstrip()
        if codes:
            label = lambda m: m.name if m.group != "more" else f"{m.name} ({m.country})"  # noqa: E731
            by = lambda ok: [label(sc.COMPS[c]) for c in codes if bool(ver[c].get("pass")) == ok]  # noqa: E731
            alone, waits = by(True), by(False)
            cav["model"] = (cav["model"] + COMPS_NOTE + ":" + " no price of theirs was ever measured. "
                            + (f"The pick is the model alone's in {_names(alone)}, where it beat the competition's "
                               "own rates and the home edge alone in both measured periods. " if alone else "")
                            + (f"{_names(waits)} {'has' if len(waits) == 1 else 'have'} no pick until a price is "
                               "posted. " if waits else "")
                            + "Each one's own numbers are with it.").strip()
    d["matches"] = [m for m in d.get("matches", []) if m.get("league") not in sc.COMPS] + cards
    d["results"] = [r for r in d.get("results", []) if r.get("league") not in sc.COMPS] + results
    nia = d.setdefault("not_in_app", {})
    for c in sc.COMPS:
        nia.pop(c, None)
        if not play[c][0]:
            m = sc.COMPS[c]
            nia[c] = {"name": m.name, "short": m.short, "country": m.country, "group": m.group,
                      "caveats": [play[c][1]]}
    path.write_text(json.dumps(d, indent=1, sort_keys=True, allow_nan=False) + "\n")


def _merge_performance(path, codes, ver, rec):
    d = json.loads(path.read_text())
    b = d.setdefault("backtest", {})
    b["by_league"] = [r for r in b.get("by_league", []) if r.get("code") not in sc.COMPS] + \
        [backtest_row(c, ver[c]) for c in codes]
    t = d.setdefault("track_record", {})
    bl = t.setdefault("by_league", {})
    for c in sc.COMPS:
        bl.pop(c, None)
    bl.update(rec)
    bg = t.setdefault("by_group", {})
    for g in sc.GROUPS:
        mine = [rec[c] for c in codes if sc.COMPS[c].group == g]
        if mine:
            bg[g] = {k: sum(x[k] for x in mine) for k in ("settled", "correct", "pending", "provisional",
                                                           "corrected", "logged_no_pick")}
        else:
            bg.pop(g, None)
    path.write_text(json.dumps(d, indent=1, sort_keys=True, allow_nan=False) + "\n")
