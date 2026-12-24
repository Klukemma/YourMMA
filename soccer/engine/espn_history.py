"""Past results from ESPN's public scoreboard, for the competitions
football-data.co.uk does not carry: the European cups (Champions League,
Europa League, Conference League), leagues such as the Saudi Pro League and
the A-League, the South American cups and the domestic cups. Snapshotted
into soccer/data/espn_history/ so the measurement and the live run read
stored files; the development sandbox cannot reach ESPN, so this runs on
GitHub's machines (soccer.yml, mode sync-history - free, no Odds API).

HOW IT ASKS. ESPN's scoreboard answers one day per request (a date range is
an HTTP 400 - soccer_feed's probe). Each answer also carries the season's
CALENDAR and the season's start and end. So, for a cup: ask one day, read
that season's calendar, ask each listed day up to today, write the season,
then ask the day after the season's end (between two seasons ESPN answers
the last one: a fortnight on). The first run (2026-12-23, 9,973 requests)
found that a past season's calendar lists nearly every day of its year
(UCL 2004-2018: 339-371 days for about 210 events), so a LEAGUE is asked one
club's schedule at a time instead (sync_by_teams: the clubs ESPN lists now
seed the season in play, every opponent met is followed, and a season's
clubs seed the one before) - about 20 requests a season, not 360; where the
schedules answer nothing it is walked by day. A season whose end has passed
and whose every request was answered is COMPLETE and never asked again; one
the budget interrupted is resumed where it stopped; the season in play is
asked again on every run.

POLITE. One request at a time, PAUSE seconds apart, User-Agent
"lines-probe/1.0"; a competition stops after FAILS_IN_A_ROW failed requests
in a row, and the whole sync after BUDGET_S seconds (what it has is kept
and the next run goes on from there).

WHAT IS KEPT, per event (COLUMNS): ESPN's event id, its season (ESPN's
year: the year the season starts) and phase (ESPN's season slug:
"group-stage", "round-of-16", "league-phase", "clausura", ...), the
kickoff (UTC), ESPN's status name, state and completed flag, both clubs
(ESPN team id, display name, abbreviation), the score as ESPN gives it -
which, after extra time, includes extra time - and the score at 90 minutes
(hg90, ag90): the same score for a match that ended in normal time; after
extra time, counted from ESPN's scoring plays at minutes up to 90 (stoppage
time "90'+3'" included) - only where those plays add up to the final score,
else empty (a 1X2 price is settled at 90 minutes). The shoot-out, the
neutral-ground flag, the venue's country, the leg and ESPN's note (an
aggregate), and the first bookmaker's home/draw/away decimal price where
the board carries one (kept, never read by a pick). No club is mapped
here: the names are ESPN's, the ids ESPN's identity for a club.

    python soccer/engine/espn_history.py [--only uefa.champions,ksa.1] [--budget 3600]
"""

import argparse
import csv
import gzip
import io
import json
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "espn_history"
INDEX = OUT / "index.json"
UA = {"User-Agent": "lines-probe/1.0"}
BOARD = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={day}&limit=300"
PAUSE = 0.3
FAILS_IN_A_ROW = 5
BUDGET_S = 100 * 60
TIMEOUT = 30

# slug: (first season to ask - ESPN's year, a day inside such a season as MM-DD)
# In the order they are asked: the European cups, then the domestic leagues
# (the Saudi Pro League first), then the South American cups, then the
# domestic cups.
COMPETITIONS = {
    "uefa.champions": (2004, "11-15"),
    "uefa.europa": (2004, "11-15"),
    "uefa.europa.conf": (2021, "11-15"),
    "ksa.1": (2008, "11-15"),
    "aus.1": (2008, "12-15"),
    "kor.1": (2010, "06-15"),
    "cro.1": (2010, "11-15"),
    "cze.1": (2010, "11-15"),
    "isr.1": (2010, "11-15"),
    "col.1": (2010, "06-15"),
    "chi.1": (2010, "06-15"),
    "uru.1": (2010, "06-15"),
    "egy.1": (2010, "12-15"),
    "conmebol.libertadores": (2008, "05-15"),
    "conmebol.sudamericana": (2008, "07-15"),
    "eng.fa": (2008, "01-15"),
    "esp.copa_del_rey": (2008, "01-15"),
    "ger.dfb_pokal": (2008, "10-15"),
    "ita.coppa_italia": (2008, "01-15"),
    "fra.coupe_de_france": (2008, "01-15"),
}

# Leagues are asked one club's schedule at a time (sync_by_teams: a season of a
# 16-club league is about 20 requests, not one per day of the calendar - ESPN's
# calendars for past seasons list nearly every day of the year); the cups day
# by day, whose boards carry the scoring plays the score at 90 minutes is read
# from. A league whose schedules answer nothing is walked by day instead.
BY_TEAM = {"ksa.1", "aus.1", "kor.1", "cro.1", "cze.1", "isr.1", "col.1", "chi.1", "uru.1", "egy.1"}

COLUMNS = ["event_id", "slug", "season", "phase", "kickoff_utc", "status", "state", "completed",
           "home_id", "home", "home_abbr", "away_id", "away", "away_abbr", "hg", "ag", "hg90", "ag90",
           "pen_h", "pen_a", "neutral", "venue_country", "leg", "note", "book", "odds_h", "odds_d", "odds_a",
           "seen_at"]
NORMAL_TIME = {"STATUS_FULL_TIME", "STATUS_FINAL"}
EXTRA_TIME = {"STATUS_FINAL_AET", "STATUS_FINAL_PEN", "STATUS_END_OF_EXTRATIME", "STATUS_FINAL_ET"}


def now_utc():
    return datetime.now(timezone.utc)


def stamp(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url):
    import requests
    r = requests.get(url, timeout=TIMEOUT, headers=UA)
    return r.status_code, r.content


# ------------------------------------------------------------------ parsing

def _int(x):
    """A goal count: a number, a string, or a team schedule's
    {"value": 2.0, "displayValue": "2"}."""
    if isinstance(x, dict):
        x = x.get("value", x.get("displayValue"))
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _minute(display):
    """"45'+3'" -> 45, "90'+2'" -> 90, "105'" -> 105; None if unreadable."""
    m = re.match(r"\s*(\d+)", str(display or ""))
    return int(m.group(1)) if m else None


def score_at_90(comp, home_id, away_id, hg, ag, status):
    """(hg90, ag90): the final score for a match ended in normal time; after
    extra time, ESPN's scoring plays up to minute 90 - only where all its
    scoring plays (shoot-out left out) add up to the final score; else
    (None, None)."""
    if status in NORMAL_TIME:
        return hg, ag
    if status not in EXTRA_TIME or hg is None or ag is None:
        return None, None
    tot = {home_id: 0, away_id: 0}
    upto = {home_id: 0, away_id: 0}
    for d in comp.get("details") or []:
        if not d.get("scoringPlay") or d.get("shootout"):
            continue
        tid = str((d.get("team") or {}).get("id"))
        minute = _minute((d.get("clock") or {}).get("displayValue"))
        if tid not in tot or minute is None:
            return None, None
        tot[tid] += 1
        if minute <= 90:
            upto[tid] += 1
    if (tot[home_id], tot[away_id]) != (hg, ag):
        return None, None
    return upto[home_id], upto[away_id]


def first_price(comp):
    """(book, home, draw, away) decimal prices from the board's first odds
    block that has all three, else Nones (soccer_feed.espn_prices' shapes)."""
    try:
        import soccer_feed
        got = soccer_feed.espn_prices(comp)
    except Exception:                                    # noqa: BLE001 - a price is never needed here
        got = []
    if not got:
        return None, None, None, None
    q = got[0]
    return q["book"], q["home_dec"], q["draw_dec"], q["away_dec"]


def parse_event(e, slug, seen_at):
    """One ESPN event -> a COLUMNS dict, or None (no home and away side)."""
    comp = (e.get("competitions") or [{}])[0]
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    if "home" not in sides or "away" not in sides:
        return None
    h, a = sides["home"], sides["away"]
    ht, at = h.get("team") or {}, a.get("team") or {}
    kind = (comp.get("status") or e.get("status") or {}).get("type") or {}
    status = kind.get("name")
    done = kind.get("completed") is True and kind.get("state") == "post"
    hg = _int(h.get("score")) if done else None
    ag = _int(a.get("score")) if done else None
    hid, aid = str(ht.get("id")), str(at.get("id"))
    hg90, ag90 = score_at_90(comp, hid, aid, hg, ag, status) if done else (None, None)
    book, oh, od, oa = first_price(comp)
    leg = comp.get("leg")
    notes = comp.get("notes") or []
    return {
        "event_id": str(e.get("id")), "slug": slug, "season": (e.get("season") or {}).get("year"),
        "phase": (e.get("season") or {}).get("slug"), "kickoff_utc": comp.get("date") or e.get("date"),
        "status": status, "state": kind.get("state"), "completed": bool(kind.get("completed")),
        "home_id": hid, "home": ht.get("displayName"), "home_abbr": ht.get("abbreviation"),
        "away_id": aid, "away": at.get("displayName"), "away_abbr": at.get("abbreviation"),
        "hg": hg, "ag": ag, "hg90": hg90, "ag90": ag90,
        "pen_h": _int(h.get("shootoutScore")), "pen_a": _int(a.get("shootoutScore")),
        "neutral": comp.get("neutralSite"),
        "venue_country": ((comp.get("venue") or e.get("venue") or {}).get("address") or {}).get("country"),
        "leg": (leg or {}).get("value") if isinstance(leg, dict) else leg,
        "note": "; ".join(str(n.get("headline")) for n in notes if isinstance(n, dict) and n.get("headline")) or None,
        "book": book, "odds_h": oh, "odds_d": od, "odds_a": oa, "seen_at": seen_at,
    }


def calendar_days(league):
    """The days a scoreboard's league block lists (calendarType "day": ISO
    stamps; a list of sections: every day from each startDate to endDate)."""
    out = set()
    for c in league.get("calendar") or []:
        if isinstance(c, str):
            out.add(c[:10])
        elif isinstance(c, dict):
            for ent in c.get("entries") or [c]:
                s, t = str(ent.get("startDate", ""))[:10], str(ent.get("endDate", ""))[:10]
                if s and t:
                    d0, d1 = date.fromisoformat(s), date.fromisoformat(t)
                    while d0 <= d1:
                        out.add(d0.isoformat())
                        d0 += timedelta(days=1)
    return sorted(out)


# ------------------------------------------------------------------ files

def season_path(slug, season, root=OUT):
    return root / slug / f"{season}.csv.gz"


def write_season(rows, slug, season, root=OUT):
    """Sorted by kickoff and id; gzip with mtime 0, rewritten only when the
    text changes. Returns True if it wrote."""
    rows = sorted(rows, key=lambda r: (str(r["kickoff_utc"]), r["event_id"]))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    text = buf.getvalue()
    path = season_path(slug, season, root)
    if path.exists() and gzip.decompress(path.read_bytes()).decode() == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(text.encode())
    return True


def read_season(slug, season, root=OUT):
    path = season_path(slug, season, root)
    if not path.exists():
        return []
    return list(csv.DictReader(io.StringIO(gzip.decompress(path.read_bytes()).decode())))


def load_index(path=INDEX):
    return json.loads(path.read_text()) if path.exists() else {}


def save_index(index, path=INDEX):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")


# ------------------------------------------------------------------ the sync

class Budget:
    def __init__(self, seconds):
        self.start, self.seconds = time.monotonic(), seconds

    def spent(self):
        return time.monotonic() - self.start > self.seconds


def board(slug, day, fetch=get):
    """(status, payload or None) for one day."""
    status, body = fetch(BOARD.format(slug=slug, day=day.replace("-", "")))
    if status != 200:
        return status, None
    try:
        return status, json.loads(body)
    except ValueError:
        return "unreadable", None


def _text(x):
    return "" if x is None else str(x)


def _same(a, b):
    """Two rows that differ at most in when they were seen."""
    return all(_text(a.get(k)) == _text(b.get(k)) for k in COLUMNS if k != "seen_at")


def _merge_write(rows, slug, year, root):
    """What is on file stays: a re-fetch only adds or updates events, and a
    final score on file is never dropped. Returns (events, finals)."""
    old = {r["event_id"]: r for r in read_season(slug, year, root)}
    for k, r in rows.items():
        if k in old and old[k].get("hg") not in (None, "") and r.get("hg") is None:
            continue
        if k in old and _same(old[k], r):
            continue                                  # seen again, unchanged: it keeps when it was first seen
        old[k] = r
    if old:
        write_season(list(old.values()), slug, year, root)
    finals = sum(1 for r in old.values() if str(r.get("completed")) in ("True", "true") and r.get("hg") not in (None, ""))
    return len(old), finals


def _next_day(day, n):
    return (date.fromisoformat(day) + timedelta(days=n)).isoformat()


def sync_competition(slug, index, today, budget, fetch=get, log=print, root=OUT, pause=PAUSE):
    """Walk `slug`'s seasons day by day, from its first, as the module's
    notes say. Updates index[slug] in place; returns the requests made.
    A season interrupted (the budget, a failed day) is resumed: the days
    after the last one asked, and the days that failed."""
    first, md = COMPETITIONS[slug]
    seasons = index.setdefault(slug, {})
    day = f"{first}-{md}"
    asked, fails = 0, 0
    tday = today.isoformat()
    while day <= tday and not budget.spent():
        done = next((s for s, v in seasons.items() if v.get("complete") and v.get("start", "9") <= day
                     <= v.get("end", "0")), None)
        if done:
            day = _next_day(seasons[done]["end"], 1)
            continue
        status, payload = board(slug, day, fetch)
        asked += 1
        time.sleep(pause)
        if payload is None:
            fails += 1
            log(f"   {slug} {day}: {status}")
            if status == 404 or fails >= FAILS_IN_A_ROW:
                index.setdefault("_errors", {})[slug] = f"{status} at {day}"
                return asked
            day = _next_day(day, 30)
            continue
        fails = 0
        league = (payload.get("leagues") or [{}])[0]
        season = (league.get("season") or {})
        year = season.get("year")
        start = str(league.get("calendarStartDate") or season.get("startDate") or "")[:10]
        end = str(league.get("calendarEndDate") or season.get("endDate") or "")[:10]
        if year is None or not start or not end:
            log(f"   {slug} {day}: no season block; a year on")
            day = _next_day(day, 365)
            continue
        if day < start:
            # ESPN's first season (or the next) starts later: go there
            log(f"   {slug} {day}: before ESPN's season {year} ({start}..{end}); on to its start")
            day = start
            continue
        if day > end:
            # between two seasons: ESPN answers the last one; a fortnight on
            log(f"   {slug} {day}: between seasons (ESPN answered {year} {start}..{end}); a fortnight on")
            day = _next_day(day, 14)
            continue
        info = seasons.get(str(year)) or {}
        listed = calendar_days(league)
        if league.get("calendarIsWhitelist") is False:      # the calendar lists the days WITHOUT events
            every, d0 = [], date.fromisoformat(start)
            while d0.isoformat() <= min(end, tday):
                every.append(d0.isoformat())
                d0 += timedelta(days=1)
            listed = sorted(set(every) - set(listed))
        days = [d for d in listed if start <= d <= end and d <= tday]
        # resuming: only the days after the last one asked, and those that failed
        through, missing = info.get("asked_through"), set(info.get("missing_days") or [])
        if through:
            days = [d for d in days if d > through or d in missing]
        rows = {}
        for e in payload.get("events") or []:
            r = parse_event(e, slug, stamp(now_utc()))
            if r:
                rows[r["event_id"]] = r
        missing = set()
        last = through or ""
        for d in days:
            if d == day:
                last = max(last, d)
                continue
            if budget.spent():
                break
            st, p = board(slug, d, fetch)
            asked += 1
            time.sleep(pause)
            last = max(last, d)
            if p is None:
                missing.add(d)
                fails += 1
                log(f"   {slug} {d}: {st}")
                if fails >= FAILS_IN_A_ROW:
                    break
                continue
            fails = 0
            for e in p.get("events") or []:
                r = parse_event(e, slug, stamp(now_utc()))
                if r:
                    rows[r["event_id"]] = r
        events, finals = _merge_write(rows, slug, year, root)
        walked = all(d <= last for d in days)
        complete = walked and not missing and end < tday
        seasons[str(year)] = {"start": start, "end": end, "days": len(listed), "events": events, "finals": finals,
                              "complete": complete, "name": season.get("displayName"), "route": "days",
                              "asked_through": None if complete or end >= tday else last,
                              "missing_days": sorted(missing), "fetched_at": stamp(now_utc())}
        log(f"   {slug} {year} ({start}..{end}): {len(days)} days asked, {events} events, {finals} final"
            f"{'' if complete else ' - not complete'}")
        if fails >= FAILS_IN_A_ROW:
            index.setdefault("_errors", {})[slug] = f"{FAILS_IN_A_ROW} failures in a row in {year}"
            return asked
        if not walked:
            return asked                                   # the budget ran out inside this season
        day = _next_day(end, 1)
    return asked


# ------------------------------------------------------------------ by team

TEAMS = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams"
SCHEDULE = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams/{team}/schedule?season={year}"
MAX_TEAMS = 80


def _json(fetch, url):
    status, body = fetch(url)
    if status != 200:
        return status, None
    try:
        return status, json.loads(body)
    except ValueError:
        return "unreadable", None


def season_of_day(slug, today):
    """ESPN's year of the season in play on `today`: the year it starts."""
    first, md = COMPETITIONS[slug]
    month = int(md[:2])
    calendar = month <= 7 and slug not in CROSS_YEAR
    return today.year if calendar or today.month >= 7 else today.year - 1


# Leagues whose season crosses the new year although their mid-season day is
# in the first half of the year (the A-League: October to May).
CROSS_YEAR = {"aus.1"}


def sync_by_teams(slug, index, today, budget, fetch=get, log=print, root=OUT, pause=PAUSE):
    """A league's seasons one club's schedule at a time (one request per club
    and season instead of one per day): start from the clubs ESPN lists now
    and those of the season after, and follow every opponent met. Returns
    (requests, worked): worked False when no schedule answered with an
    event for the season in play (the caller then walks the days)."""
    first, _ = COMPETITIONS[slug]
    seasons = index.setdefault(slug, {})
    asked = 0
    st, teams = _json(fetch, TEAMS.format(slug=slug))
    asked += 1
    time.sleep(pause)
    if teams is None:
        log(f"   {slug} teams: {st}")
        index.setdefault("_errors", {})[slug] = f"teams page {st}"
        return asked, False
    seeds = []
    for sp in (teams.get("sports") or [{}]):
        for lg in sp.get("leagues") or [{}]:
            for t in lg.get("teams") or []:
                tid = str((t.get("team") or {}).get("id") or "")
                if tid:
                    seeds.append(tid)
    if not seeds:
        index.setdefault("_errors", {})[slug] = "teams page lists no club"
        return asked, False
    current = season_of_day(slug, today)
    worked = None
    for year in range(current, first - 1, -1):              # newest first: its clubs seed the season before
        if budget.spent():
            break
        info = seasons.get(str(year)) or {}
        if info.get("complete"):
            seeds = info.get("teams") or seeds
            continue
        queue, seen, rows, failed = list(dict.fromkeys(seeds)), set(), {}, 0
        played = set()
        while queue and len(seen) < MAX_TEAMS and not budget.spent():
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
                r = parse_event(e, slug, stamp(now_utc()))
                if not r:
                    continue
                rows[r["event_id"]] = r
                for side in ("home_id", "away_id"):
                    played.add(r[side])
                    if r[side] not in seen:
                        queue.append(r[side])
        if year == current:
            worked = bool(rows)
            if not worked:
                log(f"   {slug} {year}: no club's schedule had an event - the days instead")
                return asked, False
        if not rows and not failed:
            log(f"   {slug} {year}: no events in any club's schedule; earlier seasons not asked")
            seasons[str(year)] = {"events": 0, "finals": 0, "complete": True, "route": "teams", "teams": [],
                                  "fetched_at": stamp(now_utc())}
            break
        events, finals = _merge_write(rows, slug, year, root)
        complete = not queue and not failed and year < current
        seasons[str(year)] = {"events": events, "finals": finals, "complete": complete, "route": "teams",
                              "teams": sorted(played), "asked": len(seen), "failed": failed,
                              "fetched_at": stamp(now_utc())}
        log(f"   {slug} {year} (by club): {len(seen)} schedules, {len(played)} clubs, {events} events, {finals} final"
            f"{'' if complete else ' - not complete'}")
        seeds = sorted(played) or seeds
    return asked, True


def sync(only=None, budget_s=BUDGET_S, fetch=get, log=print, root=OUT, index_path=None, today=None, pause=PAUSE):
    index_path = index_path or (root / "index.json")
    index = load_index(index_path)
    today = today or now_utc().date()
    budget = Budget(budget_s)
    total = 0
    for slug in (only or COMPETITIONS):
        if budget.spent():
            log(f"   budget of {budget_s} s spent: {slug} and after not asked this run")
            break
        log(f"{slug}")
        # _errors keeps each competition's last failure until it is asked
        # again (a run of a few competitions keeps the others'): the app's
        # reason for one with no history
        errs = index.get("_errors") or {}
        errs.pop(slug, None)
        if not errs:
            index.pop("_errors", None)
        try:
            if slug in BY_TEAM:
                n, worked = sync_by_teams(slug, index, today, budget, fetch, log, root, pause)
                total += n
                if worked:
                    continue
            total += sync_competition(slug, index, today, budget, fetch, log, root, pause)
        except Exception as err:                         # noqa: BLE001 - one competition never stops the rest
            index.setdefault("_errors", {})[slug] = f"{err.__class__.__name__}: {err}"[:200]
            log(f"   {slug}: {err.__class__.__name__}: {err}")
        index["_last_run"] = {"at": stamp(now_utc()), "requests": total}
        save_index(index, index_path)
    log(f"{total} requests")
    return index


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated ESPN slugs (default: every one, in order)")
    ap.add_argument("--budget", type=int, default=BUDGET_S, help="seconds before the sync stops asking")
    a = ap.parse_args(argv)
    only = [s for s in a.only.split(",") if s] or None
    unknown = [s for s in only or [] if s not in COMPETITIONS]
    if unknown:
        raise SystemExit(f"unknown competitions: {unknown}")
    sync(only, a.budget)
    return 0


if __name__ == "__main__":
    sys.exit(main())
