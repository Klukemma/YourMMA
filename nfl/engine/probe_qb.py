"""F1-14's probe: does ESPN name the starting quarterback before kickoff?

For two game weeks (PROBE_FROM to PROBE_UNTIL), each dispatcher run that buys
the lines close to a kickoff window (ODDS_REFRESH "lines" or "final", about 80
minutes before it) asks ESPN, for every game starting within WINDOW_MINUTES,
for the game's summary and both teams' depth charts, and keeps only what they
say about quarterbacks - never the raw replies:

  summary    every athlete it lists at QB, with any "starter" flag beside him
             and where in the reply he was found (the reply's shape before
             kickoff is what the probe is finding out)
  depth      each team's first quarterback on its depth chart

one line per game in nfl/data/qb_probe/<season>.jsonl. Once the games are
played, report() sets those names against the starter nflverse records and
writes nfl/data/qb_probe/report.json: in how many games ESPN named the starter
before kickoff, by each source.

THE DECISION (F1-14, approved): only if ESPN names the starter before kickoff
in at least 90% of games does the final-hour run show "QB differs from the
projection" on the card - shown, never applied; any automatic swap needs its
own pre-registered test. A probe never stops the run: every failure is a line
in the file saying what failed.
"""
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))
import nfl_data as nd  # noqa: E402

OUT = nd.DATA / "qb_probe"
PROBE_FROM, PROBE_UNTIL = "2026-12-23", "2027-01-05"     # Weeks 16 and 17
WINDOW_MINUTES = 150
DECIDE_SHARE = 0.90
UA = {"User-Agent": "lines-probe/1.0"}
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates={day}"
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={event}"
DEPTH = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team}/depthcharts"
# ESPN's abbreviations where nflverse's differ.
ESPN_TO_NFLVERSE = {"WSH": "WAS", "LAR": "LA"}


def get(url):
    """(status, parsed JSON or None)."""
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception as e:                               # noqa: BLE001 - a probe reports, never stops
        return repr(e)[:120], None


def _is_qb(node):
    pos = node.get("position")
    if isinstance(pos, dict):
        pos = pos.get("abbreviation") or pos.get("name")
    return str(pos or "").upper() in ("QB", "QUARTERBACK")


def quarterbacks(reply, path=""):
    """Every athlete the reply lists at QB: [{name, id, starter, path}] - a
    walk of the whole reply, since its shape before kickoff is unknown."""
    out = []
    if isinstance(reply, dict):
        athlete = reply.get("athlete") if isinstance(reply.get("athlete"), dict) else None
        if athlete is not None and (_is_qb(reply) or _is_qb(athlete)):
            out.append({"name": athlete.get("displayName") or athlete.get("fullName"), "id": athlete.get("id"),
                        "starter": reply.get("starter"), "path": path})
        for k, v in reply.items():
            if k != "athlete":
                out += quarterbacks(v, f"{path}/{k}")
    elif isinstance(reply, list):
        for i, v in enumerate(reply):
            out += quarterbacks(v, f"{path}[{i}]")
    return out


def depth_qb1(reply):
    """The first quarterback a depth-chart reply lists: under a "qb"
    position, the athlete in the lowest slot (or listed first)."""
    found = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if str(k).lower() == "qb" and isinstance(v, dict) and isinstance(v.get("athletes"), list):
                    found.append(v["athletes"])
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(reply)
    for athletes in found:
        ranked = sorted((a for a in athletes if isinstance(a, dict)), key=lambda a: a.get("slot", 99))
        for a in ranked:
            who = a.get("athlete") if isinstance(a.get("athlete"), dict) else a
            name = who.get("displayName") or who.get("fullName")
            if name:
                return {"name": name, "id": who.get("id")}
    return None


def _teams(event):
    comp = (event.get("competitions") or [{}])[0]
    out = {}
    for c in comp.get("competitors") or []:
        abbr = (c.get("team") or {}).get("abbreviation")
        out[c.get("homeAway")] = {"abbr": ESPN_TO_NFLVERSE.get(abbr, abbr), "id": (c.get("team") or {}).get("id")}
    return out


def due(games, now):
    """The schedule's games starting within WINDOW_MINUTES of `now` (naive
    UTC), inside the probe's weeks."""
    now = pd.Timestamp(now).tz_localize(None) if pd.Timestamp(now).tzinfo else pd.Timestamp(now)
    if not (pd.Timestamp(PROBE_FROM) <= now <= pd.Timestamp(PROBE_UNTIL)):
        return games.iloc[0:0]
    k = pd.to_datetime(games["kickoff"])
    return games[(k > now) & (k <= now + pd.Timedelta(minutes=WINDOW_MINUTES))]


def probe(games, now, fetch=get, out_dir=OUT, log=print):
    """Ask ESPN about each due game's quarterbacks and keep one line a game.
    Returns how many lines were kept. Never raises."""
    try:
        games = due(games, now)
        if not len(games):
            return 0
        now = pd.Timestamp(now).tz_localize(None) if pd.Timestamp(now).tzinfo else pd.Timestamp(now)
        days = sorted({pd.Timestamp(k).strftime("%Y%m%d") for k in games["kickoff"]}
                      | {(pd.Timestamp(k) - pd.Timedelta(hours=8)).strftime("%Y%m%d") for k in games["kickoff"]})
        events = {}
        for day in days:
            status, board = fetch(SCOREBOARD.format(day=day))
            for ev in (board or {}).get("events") or []:
                t = _teams(ev)
                if "home" in t and "away" in t:
                    events[(t["away"]["abbr"], t["home"]["abbr"])] = (ev.get("id"), t)
        lines = []
        for g in games.itertuples(index=False):
            found = events.get((g.away, g.home))
            line = {"game_id": g.game_id, "asked_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "minutes_before": round((pd.Timestamp(g.kickoff) - now).total_seconds() / 60)}
            if found is None:
                lines.append(dict(line, missing="no ESPN event matched by teams and day"))
                continue
            event_id, teams = found
            status, summary = fetch(SUMMARY.format(event=event_id))
            line.update(event_id=event_id, summary_status=status, summary_qbs=quarterbacks(summary or {}))
            for side in ("home", "away"):
                st, depth = fetch(DEPTH.format(team=teams[side]["id"]))
                line[f"{side}_depth_status"] = st
                line[f"{side}_depth_qb1"] = depth_qb1(depth or {})
            lines.append(line)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{int(games['season'].iloc[0])}.jsonl"
        with path.open("a") as f:
            for line in lines:
                f.write(json.dumps(line, sort_keys=True) + "\n")
        log(f"   [qb probe] {len(lines)} games asked about their quarterbacks")
        return len(lines)
    except Exception as err:                                # noqa: BLE001
        log(f"   [qb probe] not run: {type(err).__name__}: {str(err)[:160]}")
        return 0


def _norm(name):
    return " ".join(str(name or "").lower().replace(".", "").replace("'", "").split())


def report(games, out_dir=OUT):
    """Per game probed and since played: whether the depth chart's first
    quarterback, and whether a summary QB flagged starter, was the one
    nflverse says started - and the shares, against DECIDE_SHARE."""
    rows = []
    for path in sorted(Path(out_dir).glob("*.jsonl")):
        rows += [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    played = games[games["played"]].set_index("game_id")
    last = {}
    for r in rows:
        if r["game_id"] in played.index and r.get("minutes_before", -1) > 0:
            last[r["game_id"]] = r                      # the latest ask before kickoff
    per = []
    for gid, r in sorted(last.items()):
        g = played.loc[gid]
        for side in ("home", "away"):
            started = g[f"{side}_qb"]
            depth = (r.get(f"{side}_depth_qb1") or {}).get("name")
            flagged = [q["name"] for q in r.get("summary_qbs") or [] if q.get("starter") is True]
            per.append({"game_id": gid, "side": side, "started": started, "depth_qb1": depth,
                        "depth_right": None if depth is None else _norm(depth) == _norm(started),
                        "summary_starter": flagged or None,
                        "summary_right": None if not flagged else any(_norm(n) == _norm(started) for n in flagged)})

    def share(key):
        named = [p for p in per if p[key] is not None]
        return {"named": len(named), "of": len(per), "right": sum(p[key] for p in named),
                "share_of_all": (sum(p[key] for p in named) / len(per)) if per else None}
    out = {"team_games": len(per), "depth_chart": share("depth_right"), "summary": share("summary_right"),
           "decide_share": DECIDE_SHARE, "rows": per}
    best = max((out["depth_chart"]["share_of_all"] or 0), (out["summary"]["share_of_all"] or 0))
    out["wire_the_flag"] = bool(per) and best >= DECIDE_SHARE
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    r = report(nd.load_games())
    print({k: v for k, v in r.items() if k != "rows"})
