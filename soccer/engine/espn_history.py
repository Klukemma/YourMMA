"""Past results from ESPN's public scoreboard, for the competitions
football-data.co.uk does not carry: the European cups (Champions League,
Europa League, Conference League), leagues such as the Saudi Pro League and
the A-League, the South American cups and the domestic cups. Snapshotted
into soccer/data/espn_history/ so the measurement and the live run read
stored files; the development sandbox cannot reach ESPN, so this runs on
GitHub's machines (soccer.yml, mode sync-history - free, no Odds API).

HOW IT ASKS. ESPN's scoreboard answers one day per request (a date range is
an HTTP 400 - soccer_feed's probe). Each answer also carries the season's
CALENDAR - a whitelist of the days that have events - and the season's
start and end. So, per competition: ask one day, read that season's
calendar, ask each listed day up to today, write the season, then ask the
day after the season's end (the next season). A season ESPN has nothing
for is one request. A season whose end has passed and whose every day was
answered is COMPLETE and never asked again; the season in play is asked
again on every run (its days up to today).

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
PAUSE = 0.4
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


def sync_competition(slug, index, today, budget, fetch=get, log=print, root=OUT, pause=PAUSE):
    """Walk `slug`'s seasons from its first, as the module's notes say.
    Updates index[slug] in place; returns the number of requests made."""
    first, md = COMPETITIONS[slug]
    seasons = index.setdefault(slug, {})
    day = f"{first}-{md}"
    asked, fails = 0, 0
    seen_years = set()
    while day <= today.isoformat() and not budget.spent():
        # a season already complete on file: jump past it without asking
        done = next((s for s, v in seasons.items() if v.get("complete") and v.get("start", "9") <= day
                     <= v.get("end", "0")), None)
        if done:
            day = (date.fromisoformat(seasons[done]["end"]) + timedelta(days=1)).isoformat()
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
            day = (date.fromisoformat(day) + timedelta(days=365)).isoformat()
            continue
        fails = 0
        league = (payload.get("leagues") or [{}])[0]
        season = (league.get("season") or {})
        year = season.get("year")
        start = str(league.get("calendarStartDate") or season.get("startDate") or "")[:10]
        end = str(league.get("calendarEndDate") or season.get("endDate") or "")[:10]
        # ESPN answering a date outside any season it has with another
        # season's block (its current one): nothing for that date
        if year is None or not start or not end or not (start <= day <= end) or year in seen_years:
            log(f"   {slug} {day}: no season of its own (ESPN answered season {year} {start}..{end})")
            day = (date.fromisoformat(day) + timedelta(days=365)).isoformat()
            continue
        seen_years.add(year)
        listed = calendar_days(league)
        if league.get("calendarIsWhitelist") is False:      # the calendar lists the days WITHOUT events
            every, d0 = [], date.fromisoformat(start)
            while d0.isoformat() <= min(end, today.isoformat()):
                every.append(d0.isoformat())
                d0 += timedelta(days=1)
            listed = sorted(set(every) - set(listed))
        days = [d for d in listed if start <= d <= end and d <= today.isoformat()]
        rows = {}
        for e in payload.get("events") or []:
            r = parse_event(e, slug, stamp(now_utc()))
            if r:
                rows[r["event_id"]] = r
        ok = True
        for d in days:
            if d == day:
                continue
            if budget.spent():
                ok = False
                break
            st, p = board(slug, d, fetch)
            asked += 1
            time.sleep(pause)
            if p is None:
                ok = False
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
        # what is on file stays: a re-fetch only adds or updates events
        old = {r["event_id"]: r for r in read_season(slug, year, root)}
        for k, r in rows.items():
            if k in old and old[k].get("hg") not in (None, "") and r.get("hg") is None:
                continue                                   # a final score on file is never dropped
            old[k] = r
        if old:
            write_season(list(old.values()), slug, year, root)
        finals = sum(1 for r in old.values() if str(r.get("completed")) in ("True", "true") and r.get("hg") not in (None, ""))
        complete = ok and end < today.isoformat() and fails == 0
        seasons[str(year)] = {"start": start, "end": end, "days": len(days), "events": len(old), "finals": finals,
                              "complete": complete, "name": season.get("displayName"),
                              "fetched_at": stamp(now_utc())}
        log(f"   {slug} {year} ({start}..{end}): {len(days)} days, {len(old)} events, {finals} final"
            f"{'' if complete else ' - not complete'}")
        if fails >= FAILS_IN_A_ROW:
            index.setdefault("_errors", {})[slug] = f"{FAILS_IN_A_ROW} failures in a row in {year}"
            return asked
        nxt = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
        day = nxt if nxt > day else (date.fromisoformat(day) + timedelta(days=365)).isoformat()
    return asked


def sync(only=None, budget_s=BUDGET_S, fetch=get, log=print, root=OUT, index_path=None, today=None, pause=PAUSE):
    index_path = index_path or (root / "index.json")
    index = load_index(index_path)
    index.pop("_errors", None)
    today = today or now_utc().date()
    budget = Budget(budget_s)
    total = 0
    for slug in (only or COMPETITIONS):
        if budget.spent():
            log(f"   budget of {budget_s} s spent: {slug} and after not asked this run")
            break
        log(f"{slug}")
        try:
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
