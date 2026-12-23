"""Goal times, scorers and who played, from ESPN's public match summaries -
the data behind the first goal of a match and the players likeliest to
score (soccer/README.md, "First goal and likeliest scorers"). Nothing
football-data.co.uk publishes has a goal's minute or its scorer, so these
come from ESPN, snapshotted into soccer/data/espn_goals/ on GitHub's
machines (the development sandbox cannot reach ESPN): the sync-goals mode
for the past, and every predict run for the finals the feeds have just seen
(refresh, a short budget). Free: no Odds API.

WHICH MATCHES. The leagues in LEAGUES (football-data.co.uk's codes; ESPN's
slug from soccer_data's registry), ESPN's seasons FIRST_SEASON to the one in
play. A season's matches are found one club's schedule at a time, as
espn_history does (the clubs ESPN lists now seed the season in play, every
opponent met is followed, and a season's clubs seed the one before); then
one SUMMARY request per finished match - the summary is the only answer
that carries the line-ups. A season whose end has passed and whose every
final has its summary is COMPLETE and never asked again.

WHAT IS KEPT, per league and season (ESPN's year: the year it starts):

  <slug>/<year>.csv.gz          one row per finished match (MATCH_COLUMNS):
                                ESPN's event id, kickoff, both clubs (ESPN
                                ids and names), the final score, its scoring
                                plays in the order played (GOAL encoding
                                below), whether they add up to the score
                                (goals_ok), and when the summary was read.
  <slug>/<year>_players.csv.gz  one row per player who took the field
                                (PLAYER_COLUMNS): his club, position, whether
                                he started, the minute he came on (0 for a
                                starter) and went off (empty: to the end), his
                                goals (own goals apart) and own goals.
  <slug>/names.csv.gz           ESPN's athlete id and display name.
  index.json                    per league and season: events, finals, how
                                many have a summary, complete or not, the
                                clubs, when.

A scoring play is "sec|minute|team|athlete|flags": ESPN's clock in seconds
(stoppage time is ESPN's: a first-half stoppage goal reads 2700, 45:00),
the minute as ESPN prints it ("45+2"), the club the goal COUNTS FOR (an own
goal's is the other club's, whichever way ESPN files it: goals_of checks the
count against the score both ways), the player who put it in, and flags "o"
own goal, "p" penalty. The shoot-out is left out. goals_ok is False where the
plays do not add up to the final score either way: such a match is kept and
left out of every measure.

POLITE. One request at a time, PAUSE seconds apart, User-Agent
"lines-probe/1.0"; a league stops after FAILS_IN_A_ROW failed requests in a
row, the whole sync after BUDGET_S seconds - what it has is kept, the next
run goes on from there.

    python soccer/engine/espn_goals.py [--only eng.1,esp.1] [--budget 5400]
    python soccer/engine/espn_goals.py --probe     # a few raw answers as test fixtures
"""

import argparse
import csv
import gzip
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

import espn_history as eh          # noqa: E402
import soccer_data as sd           # noqa: E402

ROOT = ENGINE.parent
OUT = ROOT / "data" / "espn_goals"
PROBE_OUT = ENGINE / "tests" / "fixtures" / "feeds" / "goals"
UA = {"User-Agent": "lines-probe/1.0"}
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={event}"
TEAMS = eh.TEAMS
SCHEDULE = eh.SCHEDULE
PAUSE = 0.25
FAILS_IN_A_ROW = 8
BUDGET_S = 95 * 60
REFRESH_BUDGET_S = 120
TIMEOUT = 30
MAX_TEAMS = 60

# The leagues collected, in the order asked: the top five, whose first-goal
# and scorer numbers were measured (experiments/first_goal_test.py,
# experiments/scorers_test.py).
LEAGUES = ("E0", "SP1", "I1", "D1", "F1")
FIRST_SEASON = 2019

MATCH_COLUMNS = ["event_id", "season", "kickoff_utc", "status", "home_id", "home", "away_id", "away", "hg", "ag",
                 "goals", "goals_ok", "summary_at"]
PLAYER_COLUMNS = ["event_id", "team_id", "athlete_id", "pos", "start", "on", "off", "goals", "og"]
FINAL = {"STATUS_FULL_TIME", "STATUS_FINAL"}


def slug_of(code):
    return sd.ALL_LEAGUES[code].espn


def now_utc():
    return datetime.now(timezone.utc)


def stamp(t=None):
    return (t or now_utc()).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url):
    import requests
    r = requests.get(url, timeout=TIMEOUT, headers=UA)
    return r.status_code, r.content


def _json(fetch, url):
    try:
        status, body = fetch(url)
    except Exception as err:                       # noqa: BLE001 - a failed request is counted, never fatal
        return f"{err.__class__.__name__}", None
    if status != 200:
        return status, None
    try:
        return status, json.loads(body)
    except ValueError:
        return "unreadable", None


# ------------------------------------------------------------------ parsing

def _minute(display):
    """"45'+2'" -> (45, "45+2"); "47'" -> (47, "47"); (None, None) if unreadable."""
    s = str(display or "").replace("'", "").replace(" ", "")
    m = re.match(r"(\d+)(?:\+(\d+))?", s)
    if not m:
        return None, None
    return int(m.group(1)), m.group(1) + (f"+{m.group(2)}" if m.group(2) else "")


def _sec(clock):
    try:
        return float((clock or {}).get("value"))
    except (TypeError, ValueError):
        return None


def _athlete(d):
    """The player of a scoring play: the board's athletesInvolved, or a key
    event's participants."""
    for a in d.get("athletesInvolved") or []:
        if a.get("id"):
            return str(a["id"]), a.get("displayName")
    for p in d.get("participants") or []:
        a = p.get("athlete") or {}
        if a.get("id"):
            return str(a["id"]), a.get("displayName")
    return None, None


def _flags(d):
    """(own goal, penalty, shoot-out) of a play, in either of ESPN's shapes:
    the scoreboard's flags, or a key event's type text."""
    kind = " ".join(str((d.get("type") or {}).get(k) or "") for k in ("text", "type")).lower()
    own = bool(d.get("ownGoal")) or "own" in kind
    pen = bool(d.get("penaltyKick")) or ("penalty" in kind and "miss" not in kind and "saved" not in kind)
    shoot = bool(d.get("shootout")) or "shootout" in kind or "shoot-out" in kind
    return own, pen, shoot


def scoring_plays(summary):
    """The scoring plays of a summary (shoot-out left out), each a dict
    with sec, minute, team (as ESPN files it), athlete, name, own, pen - from
    header.competitions[0].details (the scoreboard's shape) where it has
    them, else keyEvents."""
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
    for source in (comp.get("details") or [], summary.get("keyEvents") or []):
        out = []
        for i, d in enumerate(source):
            if not d.get("scoringPlay"):
                continue
            own, pen, shoot = _flags(d)
            if shoot:
                continue
            base, shown = _minute((d.get("clock") or {}).get("displayValue"))
            sec = _sec(d.get("clock"))
            if sec is None and base is not None:
                sec = 60.0 * base
            aid, name = _athlete(d)
            out.append({"sec": sec, "minute": shown, "team": str((d.get("team") or {}).get("id") or ""),
                        "athlete": aid, "name": name, "own": own, "pen": pen, "i": i})
        if out:
            out.sort(key=lambda g: (g["sec"] if g["sec"] is not None else 1e9, g["i"]))
            return out
    return []


def goals_of(plays, home_id, away_id, hg, ag):
    """(plays with "for": the club each goal counts for, goals_ok). ESPN
    files most goals under the scorer's club; an own goal may be filed under
    either club, so both readings are tried against the final score - the
    one that adds up is kept (a match with no own goal has one reading)."""
    if hg is None or ag is None:
        return plays, False
    other = {home_id: away_id, away_id: home_id}

    def count(flip):
        n = {home_id: 0, away_id: 0}
        out = []
        for g in plays:
            t = g["team"]
            if t not in n:
                return None, None
            f = other[t] if (flip and g["own"]) else t
            n[f] += 1
            out.append(dict(g, **{"for": f}))
        return out, (n[home_id], n[away_id]) == (hg, ag)

    for flip in (False, True):
        out, ok = count(flip)
        if ok:
            return out, True
    out, _ = count(False)
    return (out if out is not None else [dict(g, **{"for": g["team"]}) for g in plays]), False


def encode_goals(goals):
    def sec(g):
        return "" if g["sec"] is None else str(int(round(g["sec"])))
    return ";".join(f"{sec(g)}|{g['minute'] or ''}|{g['for']}|{g['athlete'] or ''}|"
                    f"{'o' if g['own'] else ''}{'p' if g['pen'] else ''}" for g in goals)


def decode_goals(text):
    """[(sec or None, minute, team the goal counts for, athlete, own, pen)]."""
    out = []
    for part in str(text or "").split(";"):
        if not part:
            continue
        sec, minute, team, athlete, flags = (part.split("|") + [""] * 5)[:5]
        out.append({"sec": float(sec) if sec else None, "minute": minute, "team": team, "athlete": athlete or None,
                    "own": "o" in flags, "pen": "p" in flags})
    return out


def first_goal(row):
    """"home" / "away" / "none" for a stored match row (goals_ok), else None."""
    if str(row.get("goals_ok")) not in ("True", "true", "1"):
        return None
    goals = decode_goals(row.get("goals"))
    if not goals:
        return "none"
    t = goals[0]["team"]
    return "home" if t == str(row["home_id"]) else "away" if t == str(row["away_id"]) else None


def _stat(entry, name):
    for s in entry.get("stats") or []:
        if s.get("name") == name or s.get("abbreviation") == name:
            try:
                return int(float(s.get("value", s.get("displayValue"))))
            except (TypeError, ValueError):
                return None
    return None


def _sub_minutes(entry):
    """The minutes of a roster entry's substitutions (its "plays"), in order."""
    out = []
    for p in entry.get("plays") or []:
        if p.get("substitution"):
            base, _ = _minute((p.get("clock") or {}).get("displayValue"))
            if base is not None:
                out.append(base)
    return sorted(out)


def _flag(x):
    """subbedIn / subbedOut: a bool, or a dict ({"didSub": true, ...})."""
    if isinstance(x, dict):
        return bool(x.get("didSub", x.get("value", True)))
    return bool(x)


def players_of(summary, goals, red=None):
    """One row per player who took the field: (rows, names). From the
    summary's rosters: starter, subbedIn / subbedOut and the substitution
    minutes in each entry's plays; a red card (from the scoring-play source's
    details) ends a player's match too. Goals are counted from the scoring
    plays (own goals apart), never from a stat line."""
    red = red or {}
    scored, owned = {}, {}
    for g in goals:
        if g.get("athlete"):
            (owned if g["own"] else scored)[g["athlete"]] = (owned if g["own"] else scored).get(g["athlete"], 0) + 1
    rows, names = [], {}
    for side in summary.get("rosters") or []:
        tid = str((side.get("team") or {}).get("id") or "")
        for e in side.get("roster") or []:
            a = e.get("athlete") or {}
            aid = str(a.get("id") or "")
            if not aid or not tid:
                continue
            start = bool(e.get("starter"))
            sub_in, sub_out = _flag(e.get("subbedIn")), _flag(e.get("subbedOut"))
            if not start and not sub_in:
                continue                                   # on the bench and never came on
            if isinstance(e.get("subbedIn"), dict) or isinstance(e.get("subbedOut"), dict):
                # the other shape: each substitution carries its own clock
                def at(x):
                    return _minute(((x or {}).get("clock") or {}).get("displayValue"))[0] if isinstance(x, dict) else None
                on = 0 if start else at(e.get("subbedIn"))
                off = at(e.get("subbedOut")) if sub_out else None
            else:
                subs = _sub_minutes(e)
                on = 0 if start else (subs[0] if subs else None)
                off = None
                if sub_out:
                    outs = subs[1:] if (sub_in and not start) else subs
                    off = outs[-1] if outs else None
            if aid in red and (off is None or red[aid] < off):
                off = red[aid]
            pos = (e.get("position") or {}).get("abbreviation") or (e.get("position") or {}).get("name") or ""
            rows.append({"team_id": tid, "athlete_id": aid, "pos": pos, "start": int(start),
                         "on": on, "off": off, "goals": scored.get(aid, 0), "og": owned.get(aid, 0)})
            names[aid] = a.get("displayName") or a.get("fullName") or ""
    return rows, names


def red_cards(summary):
    """{athlete: minute} of red cards in the details / key events."""
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
    out = {}
    for d in (comp.get("details") or []) + (summary.get("keyEvents") or []):
        kind = str((d.get("type") or {}).get("text") or "").lower()
        if d.get("redCard") or "red card" in kind:
            aid, _ = _athlete(d)
            base, _ = _minute((d.get("clock") or {}).get("displayValue"))
            if aid and base is not None:
                out[aid] = min(base, out.get(aid, base))
    return out


def parse_summary(summary, match):
    """A summary -> (match row updates, player rows, names). `match`: the
    COLUMNS dict of the event (ids and score) from its schedule."""
    hid, aid = str(match["home_id"]), str(match["away_id"])
    hg, ag = eh._int(match.get("hg")), eh._int(match.get("ag"))
    goals, ok = goals_of(scoring_plays(summary), hid, aid, hg, ag)
    rows, names = players_of(summary, goals, red_cards(summary))
    return {"goals": encode_goals(goals), "goals_ok": ok, "summary_at": stamp()}, rows, names


# ------------------------------------------------------------------ files

def season_path(slug, season, root=None, players=False):
    return (root or OUT) / slug / f"{season}{'_players' if players else ''}.csv.gz"


def _write(path, rows, columns, key):
    rows = sorted(rows, key=key)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    text = buf.getvalue()
    if path.exists() and gzip.decompress(path.read_bytes()).decode() == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(text.encode())
    return True


def _read(path):
    if not path.exists():
        return []
    return list(csv.DictReader(io.StringIO(gzip.decompress(path.read_bytes()).decode())))


def read_matches(slug, season, root=None):
    return _read(season_path(slug, season, root))


def read_players(slug, season, root=None):
    return _read(season_path(slug, season, root, players=True))


def read_names(slug, root=None):
    root = root or OUT
    return {r["athlete_id"]: r["name"] for r in _read(root / slug / "names.csv.gz")}


def write_season(slug, season, matches, players, root=None):
    _write(season_path(slug, season, root), matches.values(), MATCH_COLUMNS,
           key=lambda r: (str(r.get("kickoff_utc")), str(r["event_id"])))
    _write(season_path(slug, season, root, players=True), players, PLAYER_COLUMNS,
           key=lambda r: (str(r["event_id"]), str(r["team_id"]), -int(r.get("start") or 0), str(r["athlete_id"])))


def write_names(slug, names, root=None):
    root = root or OUT
    old = read_names(slug, root)
    old.update({k: v for k, v in names.items() if v})
    _write(root / slug / "names.csv.gz", [{"athlete_id": k, "name": v} for k, v in old.items()],
           ["athlete_id", "name"], key=lambda r: r["athlete_id"])


def load_index(root=None):
    p = (root or OUT) / "index.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_index(index, root=None):
    root = root or OUT
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")


def load(codes=LEAGUES, seasons=None, root=None):
    """Every stored match and player row of the leagues `codes` (football-data
    codes), as two lists of dicts with "league" (the code) and "season"
    added; seasons: an iterable of ESPN years (default every one on file)."""
    root = root or OUT
    ms, ps = [], []
    for code in codes:
        slug = slug_of(code)
        d = root / slug
        if not d.exists():
            continue
        years = sorted(int(p.name[:4]) for p in d.glob("[0-9][0-9][0-9][0-9].csv.gz"))
        for y in years:
            if seasons is not None and y not in set(seasons):
                continue
            for r in read_matches(slug, y, root):
                ms.append(dict(r, league=code, season=y))
            for r in read_players(slug, y, root):
                ps.append(dict(r, league=code, season=y))
    return ms, ps


# ------------------------------------------------------------------ the sync

def _final(r):
    return r.get("status") in FINAL and str(r.get("completed")) in ("True", "true") and r.get("hg") is not None


def season_events(slug, year, seeds, fetch, budget, pause, log):
    """Every event of `slug`'s season `year` found through its clubs'
    schedules: ({event_id: espn_history COLUMNS dict}, clubs met, requests,
    failed, done) - done False when the budget stopped the walk."""
    queue, seen, rows, played, failed, asked = list(dict.fromkeys(seeds)), set(), {}, set(), 0, 0
    while queue and len(seen) < MAX_TEAMS:
        if budget.spent():
            return rows, played, asked, failed, False
        tid = queue.pop(0)
        if tid in seen:
            continue
        seen.add(tid)
        st, p = _json(fetch, SCHEDULE.format(slug=slug, team=tid, year=year))
        asked += 1
        time.sleep(pause)
        if p is None:
            failed += 1
            continue
        for e in p.get("events") or []:
            ey = (e.get("season") or {}).get("year")
            if ey is not None and int(ey) != year:
                continue
            lslug = (e.get("league") or {}).get("slug")
            if lslug and lslug != slug:
                continue
            r = eh.parse_event(e, slug, stamp())
            if not r:
                continue
            rows[r["event_id"]] = r
            for side in ("home_id", "away_id"):
                played.add(r[side])
                if r[side] not in seen:
                    queue.append(r[side])
    return rows, played, asked, failed, True


def _match_row(r, year, old=None):
    out = {k: (old or {}).get(k) for k in MATCH_COLUMNS}
    out.update({"event_id": r["event_id"], "season": year, "kickoff_utc": r["kickoff_utc"], "status": r["status"],
                "home_id": r["home_id"], "home": r["home"], "away_id": r["away_id"], "away": r["away"],
                "hg": r["hg"], "ag": r["ag"]})
    return out


def summarise(slug, year, todo, matches, players, names, fetch, budget, pause, log, fails=0):
    """Ask the summary of each event in `todo` (match rows) until the budget
    is spent; fills matches / players / names in place. Returns (asked,
    fails in a row at the end)."""
    asked = 0
    for m in todo:
        if budget.spent() or fails >= FAILS_IN_A_ROW:
            break
        st, s = _json(fetch, SUMMARY.format(slug=slug, event=m["event_id"]))
        asked += 1
        time.sleep(pause)
        if s is None:
            fails += 1
            log(f"   {slug} {year} {m['event_id']}: {st}")
            continue
        fails = 0
        upd, rows, nm = parse_summary(s, m)
        matches[m["event_id"]].update(upd)
        players[:] = [p for p in players if p["event_id"] != m["event_id"]]
        players.extend(dict(p, event_id=m["event_id"]) for p in rows)
        names.update(nm)
    return asked, fails


def sync_league(code, index, today, budget, fetch=None, log=print, root=None, pause=PAUSE, first=FIRST_SEASON,
                years=None):
    """One league's seasons, newest first (the module's notes). Returns the
    requests made."""
    fetch, root = fetch or get, root or OUT
    slug = slug_of(code)
    seasons = index.setdefault(slug, {})
    asked = 0
    st, teams = _json(fetch, TEAMS.format(slug=slug))
    asked += 1
    time.sleep(pause)
    seeds = []
    for sp in ((teams or {}).get("sports") or [{}]):
        for lg in sp.get("leagues") or [{}]:
            seeds += [str((t.get("team") or {}).get("id")) for t in lg.get("teams") or [] if (t.get("team") or {}).get("id")]
    if not seeds:
        index.setdefault("_errors", {})[slug] = f"teams page {st}: no club"
        return asked
    current = sd.season_of(today)
    for year in (years or range(current, first - 1, -1)):
        if budget.spent():
            break
        info = seasons.get(str(year)) or {}
        if info.get("complete"):
            seeds = info.get("teams") or seeds
            continue
        events, played, n, failed, walked = season_events(slug, year, seeds, fetch, budget, pause, log)
        asked += n
        old = {r["event_id"]: r for r in read_matches(slug, year, root)}
        players = read_players(slug, year, root)
        matches = dict(old)
        for k, r in events.items():
            if _final(r):
                matches[k] = _match_row(r, year, old.get(k))
        todo = sorted((m for m in matches.values() if not m.get("summary_at")),
                      key=lambda m: str(m.get("kickoff_utc")), reverse=True)
        names = {}
        got, fails = summarise(slug, year, todo, matches, players, names, fetch, budget, pause, log)
        asked += got
        if matches:
            write_season(slug, year, matches, players, root)
            write_names(slug, names, root)
        have = sum(1 for m in matches.values() if m.get("summary_at"))
        ok = sum(1 for m in matches.values() if str(m.get("goals_ok")) in ("True", "true"))
        complete = walked and not failed and year < current and have == len(matches) and len(matches) > 0
        seasons[str(year)] = {"finals": len(matches), "summaries": have, "goals_ok": ok, "complete": complete,
                              "teams": sorted(played), "schedules_failed": failed, "fetched_at": stamp()}
        log(f"   {slug} {year}: {len(matches)} finals, {have} with a summary ({got} asked now), {ok} whose goals "
            f"add up{'' if complete else ' - not complete'}")
        seeds = sorted(played) or seeds
        if fails >= FAILS_IN_A_ROW:
            index.setdefault("_errors", {})[slug] = f"{FAILS_IN_A_ROW} failed summaries in a row in {year}"
            break
    return asked


def sync(only=None, budget_s=BUDGET_S, fetch=None, log=print, root=None, today=None, pause=PAUSE):
    """Season by season, newest first, across the leagues: the season in play
    of every league first (what the app reads), then each earlier one."""
    fetch, root = fetch or get, root or OUT
    index = load_index(root)
    index.pop("_errors", None)
    today = today or now_utc().date()
    budget = eh.Budget(budget_s)
    codes = [c for c in LEAGUES if not only or slug_of(c) in only or c in only]
    total = 0
    current = sd.season_of(today)
    for year in range(current, FIRST_SEASON - 1, -1):
        for code in codes:
            if budget.spent():
                break
            try:
                total += sync_league(code, index, today, budget, fetch, log, root, pause, years=[year])
            except Exception as err:                     # noqa: BLE001 - one league never stops the rest
                index.setdefault("_errors", {})[slug_of(code)] = f"{err.__class__.__name__}: {err}"[:200]
                log(f"   {code}: {err.__class__.__name__}: {err}")
            index["_last_run"] = {"at": stamp(), "requests": total}
            save_index(index, root)
    log(f"{total} requests")
    return index


def refresh(feed_path=None, budget_s=REFRESH_BUDGET_S, fetch=None, log=print, root=None, pause=PAUSE):
    """The predict run's step: the summaries of the finals the feeds' ESPN
    rows list (soccer/data/feed.json) in LEAGUES that are not on file yet,
    into their season's file. Never fails the run; returns the summaries
    asked."""
    import soccer_feed as sfeed
    fetch, root = fetch or get, root or OUT
    feed_path = Path(feed_path or sfeed.FEED)
    try:
        rows = json.loads(feed_path.read_text()).get("rows") or []
    except (OSError, ValueError):
        return 0
    budget = eh.Budget(budget_s)
    asked = 0
    by_season = {}
    for r in rows:
        if r.get("source") == "espn" and r.get("status") == "final" and r.get("league") in LEAGUES and r.get("source_id"):
            by_season.setdefault((r["league"], int(r["season"])), []).append(r)
    for (code, year), got in sorted(by_season.items()):
        slug = slug_of(code)
        matches = {r["event_id"]: r for r in read_matches(slug, year, root)}
        new = [r for r in got if r["source_id"] not in matches or not matches[r["source_id"]].get("summary_at")]
        if not new or budget.spent():
            continue
        players = read_players(slug, year, root)
        names = {}
        todo = []
        for r in new:
            st, s = _json(fetch, SUMMARY.format(slug=slug, event=r["source_id"]))
            asked += 1
            time.sleep(pause)
            if s is None:
                continue
            m = summary_match(s, r["source_id"], year)
            if m is None:
                continue
            matches[m["event_id"]] = m
            upd, prow, nm = parse_summary(s, m)
            m.update(upd)
            players = [p for p in players if p["event_id"] != m["event_id"]]
            players.extend(dict(p, event_id=m["event_id"]) for p in prow)
            names.update(nm)
            todo.append(m)
            if budget.spent():
                break
        if todo:
            write_season(slug, year, matches, players, root)
            write_names(slug, names, root)
            log(f"   goals: {slug} {year}: {len(todo)} new finals with their scorers and line-ups")
    return asked


def summary_match(s, event_id, year):
    """A match row (MATCH_COLUMNS) from a summary's header, for a final: its
    clubs and score. None if the header is not a final."""
    comp = ((s.get("header") or {}).get("competitions") or [{}])[0]
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    kind = (comp.get("status") or {}).get("type") or {}
    if "home" not in sides or "away" not in sides or not (kind.get("completed") and kind.get("state") == "post"):
        return None
    if kind.get("name") not in FINAL:
        return None
    h, a = sides["home"], sides["away"]
    ht, at = h.get("team") or {}, a.get("team") or {}
    return {"event_id": str(event_id), "season": year, "kickoff_utc": comp.get("date"), "status": kind.get("name"),
            "home_id": str(ht.get("id")), "home": ht.get("displayName"), "away_id": str(at.get("id")),
            "away": at.get("displayName"), "hg": eh._int(h.get("score")), "ag": eh._int(a.get("score")),
            "goals": None, "goals_ok": None, "summary_at": None}


# ------------------------------------------------------------------ probe

def _prune(s):
    """A summary without the parts no parser reads (news, videos, odds,
    standings, ...), so a fixture stays small; its top-level keys listed."""
    keep = {"header", "keyEvents", "rosters", "boxscore", "format", "gameInfo"}
    out = {k: v for k, v in s.items() if k in keep}
    out["_top_keys"] = sorted(s)
    out["_commentary_head"] = (s.get("commentary") or [])[:3]
    return out


def probe(fetch=None, log=print, out=None, today=None):
    """A few raw answers saved as test fixtures (gzipped JSON): per league, a
    club's schedule this season and the summary of its latest final; for the
    first league also 2019's. ~20 requests."""
    fetch, out = fetch or get, out or PROBE_OUT
    out.mkdir(parents=True, exist_ok=True)
    today = today or now_utc().date()
    report = {}

    def save(name, payload):
        with gzip.GzipFile(out / f"{name}.json.gz", "wb", mtime=0) as f:
            f.write(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())

    for n, code in enumerate(LEAGUES):
        slug = slug_of(code)
        st, teams = _json(fetch, TEAMS.format(slug=slug))
        time.sleep(PAUSE)
        ids = [str((t.get("team") or {}).get("id")) for sp in ((teams or {}).get("sports") or [{}])
               for lg in sp.get("leagues") or [{}] for t in lg.get("teams") or []]
        report[slug] = {"teams": st, "clubs": len(ids)}
        if not ids:
            continue
        for year in ([sd.season_of(today)] + ([2019] if n == 0 else [])):
            st, sch = _json(fetch, SCHEDULE.format(slug=slug, team=ids[0], year=year))
            time.sleep(PAUSE)
            report[slug][f"schedule_{year}"] = st
            if sch is None:
                continue
            save(f"{slug}_schedule_{ids[0]}_{year}", sch)
            finals = [eh.parse_event(e, slug, stamp()) for e in sch.get("events") or []]
            finals = [r for r in finals if r and _final(r)]
            for r in finals[-2:] if n == 0 else finals[-1:]:
                st, s = _json(fetch, SUMMARY.format(slug=slug, event=r["event_id"]))
                time.sleep(PAUSE)
                report[slug][f"summary_{r['event_id']}"] = st
                if s is None:
                    continue
                save(f"{slug}_summary_{r['event_id']}", _prune(s))
                upd, rows, names = parse_summary(s, r)
                report[slug][f"parsed_{r['event_id']}"] = {"score": [r["hg"], r["ag"]], "goals": upd["goals"],
                                                           "goals_ok": upd["goals_ok"], "players": len(rows),
                                                           "starters": sum(p["start"] for p in rows)}
                log(f"{slug} {year} {r['event_id']}: " + json.dumps(report[slug][f"parsed_{r['event_id']}"]))
    (out / "probe_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated ESPN slugs or football-data codes (default: LEAGUES)")
    ap.add_argument("--budget", type=int, default=BUDGET_S, help="seconds before the sync stops asking")
    ap.add_argument("--probe", action="store_true", help="save a few raw answers as test fixtures")
    a = ap.parse_args(argv)
    if a.probe:
        probe()
        return 0
    only = [s for s in a.only.split(",") if s] or None
    known = set(LEAGUES) | {slug_of(c) for c in LEAGUES}
    unknown = [s for s in only or [] if s not in known]
    if unknown:
        raise SystemExit(f"unknown leagues: {unknown}")
    sync(only, a.budget)
    return 0


if __name__ == "__main__":
    sys.exit(main())
