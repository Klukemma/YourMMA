"""Each team's betting history: the spread, the total and the first touchdown.

The owner: "add history, % and summary for spreads, over/unders for total
points and first TD side - it would be easier to make predictions based on
all that data". These are facts about games already played, from the
closing lines nflverse files with each game (games.csv: spread_line is the
home side's expected margin, total_line the total) and the play-by-play's
first touchdown (nfl_first_td.py). Nothing here is a model or a forecast:
a team's past cover and over rates are already priced into its next line,
and the app says so beside them.

    team_trends(games, season, now, first_td=None) -> {team: block}
    league_trends(games, season, now, first_td=None) -> the league's rates

Point in time: only games played before `now` count. A game with no
closing line is counted as played but left out of the spread or total
record, said with a count; a game whose first touchdown is not on file yet
is left out of that record the same way.
"""

from __future__ import annotations

import math

import pandas as pd

RECENT = 5          # the newest games' marks shown in a row


def _num(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _played(games, season, now):
    g = games[(games["season"] == season) & games["played"].astype(bool)]
    if now is not None and "kickoff" in g:
        cut = pd.Timestamp(now)
        cut = cut.tz_convert(None) if cut.tzinfo is not None else cut
        g = g[pd.to_datetime(g["kickoff"]) < cut]
    return g.sort_values("kickoff")


def game_rows(games, season, now, first_td=None):
    """[(team, row)] per team per played game of `season`, oldest first,
    each from that team's side: its line, cover, total and first TD."""
    sides = first_td or {}
    out = []
    for _, r in _played(games, season, now).iterrows():
        hs, as_ = _num(r["home_score"]), _num(r["away_score"])
        if hs is None or as_ is None:
            continue
        spread, total_line = _num(r.get("spread_line")), _num(r.get("total_line"))
        margin_home = hs - as_
        total = hs + as_
        ou = None if total_line is None else ("O" if total > total_line else "U" if total < total_line else "P")
        side = sides.get(r["game_id"])
        for team, opp, home, us, them in ((r["home"], r["away"], True, hs, as_), (r["away"], r["home"], False, as_, hs)):
            # The team's own line: favoured by `spread` at home, the negative away.
            line = None if spread is None else (spread if home else -spread)
            margin = us - them
            if line is None:
                cover = None
            else:
                d = margin - line
                cover = "W" if d > 0 else "L" if d < 0 else "P"
            if side is None:
                ftd = None
            elif side == "":
                ftd = "none"
            else:
                ftd = "us" if (side == "home") == home else "them"
            out.append((team, {
                "week": int(r["week"]), "game_type": r.get("game_type"),
                "opp": opp, "home": home, "score": [int(us), int(them)],
                "line": line, "cover": cover, "by": None if line is None else margin - line,
                "total_line": total_line, "total": int(total), "ou": ou, "first_td": ftd,
                "fav": None if line is None or line == 0 else line > 0,
            }))
    return out


def _wlp(rows, key, w="W", l="L", p="P"):
    vals = [r[key] for r in rows if r[key] is not None]
    return [sum(v == w for v in vals), sum(v == l for v in vals), sum(v == p for v in vals)]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def block(rows):
    """One team's season: spread, total and first-TD records with splits,
    and every game newest first."""
    n = len(rows)
    lined = [r for r in rows if r["line"] is not None]
    totaled = [r for r in rows if r["total_line"] is not None]
    ftd = [r for r in rows if r["first_td"] is not None]
    recent = rows[-RECENT:][::-1]
    return {
        "games": n,
        "ats": {
            "record": _wlp(rows, "cover"),
            "home": _wlp([r for r in rows if r["home"]], "cover"),
            "away": _wlp([r for r in rows if not r["home"]], "cover"),
            "fav": _wlp([r for r in rows if r["fav"] is True], "cover"),
            "dog": _wlp([r for r in rows if r["fav"] is False], "cover"),
            "avg_by": _mean([r["by"] for r in lined]),
            "no_line": n - len(lined),
            "recent": [r["cover"] for r in recent],
        },
        "ou": {
            "record": _wlp(rows, "ou", "O", "U", "P"),
            "home": _wlp([r for r in rows if r["home"]], "ou", "O", "U", "P"),
            "away": _wlp([r for r in rows if not r["home"]], "ou", "O", "U", "P"),
            "avg_total": _mean([r["total"] for r in totaled]),
            "avg_line": _mean([r["total_line"] for r in totaled]),
            "no_line": n - len(totaled),
            "recent": [r["ou"] for r in recent],
        },
        "first_td": {
            "us": sum(r["first_td"] == "us" for r in ftd), "them": sum(r["first_td"] == "them" for r in ftd),
            "none": sum(r["first_td"] == "none" for r in ftd), "not_on_file": n - len(ftd),
            "recent": [r["first_td"] for r in recent],
        },
        "log": [{k: v for k, v in r.items() if k not in ("by", "fav")} for r in rows[::-1]],
    }


def team_trends(games, season, now, first_td=None, teams=None):
    """{team: block} for `season`, games played before `now`."""
    by = {}
    for team, row in game_rows(games, season, now, first_td):
        by.setdefault(team, []).append(row)
    teams = teams if teams is not None else sorted(by)
    return {t: block(by.get(t, [])) for t in teams}


def league_trends(games, season, now, first_td=None):
    """The league's own rates this season, to read a team's beside: home
    sides and favourites covering, overs, the home side scoring first."""
    every = [r for _, r in game_rows(games, season, now, first_td)]
    rows = [r for r in every if r["home"]]
    return {
        "games": len(rows),
        "home_ats": _wlp(rows, "cover"),
        "fav_ats": _wlp([r for r in every if r["fav"] is True], "cover"),
        "ou": _wlp(rows, "ou", "O", "U", "P"),
        "home_first_td": [sum(r["first_td"] == "us" for r in rows),
                          sum(r["first_td"] == "them" for r in rows),
                          sum(r["first_td"] == "none" for r in rows)],
    }


def payload(games, season, now, first_td=None, teams=None):
    """week.json's "trends": {"season", "teams": {team: block}, "league"}."""
    return {"season": int(season), "teams": team_trends(games, season, now, first_td, teams),
            "league": league_trends(games, season, now, first_td),
            "note": "History, not a forecast: what a team did against past closing lines is already "
                    "in the price of its next game."}


def _rate(rec):
    """"W-L(-P) (x%)" of decided games, pushes left out of the rate."""
    w, l, p = rec
    head = f"{w}-{l}" + (f"-{p}" if p else "")
    return f"{head} ({round(100 * w / (w + l))}%)" if w + l else f"{head} (no decided games)"


def markdown(trends, as_of):
    """nfl/TRENDS.md: every team's spread, total and first-TD record this
    season, one table each, from week.json's "trends" (written each run)."""
    teams, lg = trends["teams"], trends["league"]
    out = [f"# NFL {trends['season']}: spread, total and first touchdown, team by team", "",
           f"Written by nfl/engine/nfl_trends.py on each weekly run; games played before {as_of}.",
           "Closing lines from nflverse (the home side's spread and the total); the first touchdown",
           "from the play-by-play. Pushes are left out of the rates.", "",
           f"**{trends['note']}**", "",
           "## The league", "",
           f"- Games: {lg['games']}",
           f"- Home sides against the spread: {_rate(lg['home_ats'])}",
           f"- Favourites against the spread: {_rate(lg['fav_ats'])}",
           f"- Totals, over-under: {_rate(lg['ou'])}"]
    h, a, n = lg["home_first_td"]
    if h + a + n:
        out.append(f"- Home side scored the first touchdown: {h} of {h + a + n} ({round(100 * h / (h + a + n))}%)")
    out += ["", "## Season records", "",
            "| Team | Games | Spread | Home | Away | Favourite | Underdog | Over-under | Avg total vs line | Scored first TD |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(teams, key=lambda t: (-(teams[t]["ats"]["record"][0] / max(1, sum(teams[t]["ats"]["record"][:2]))), t))
    for t in order:
        b = teams[t]
        ats, ou, ft = b["ats"], b["ou"], b["first_td"]
        on = ft["us"] + ft["them"] + ft["none"]
        avg = "-" if ou["avg_total"] is None else f"{ou['avg_total']:.1f} vs {ou['avg_line']:.1f}"
        first = "-" if not on else f"{ft['us']} of {on} ({round(100 * ft['us'] / on)}%)"
        out.append(f"| {t} | {b['games']} | {_rate(ats['record'])} | {_rate(ats['home'])} | {_rate(ats['away'])} | "
                   f"{_rate(ats['fav'])} | {_rate(ats['dog'])} | {_rate(ou['record'])} | {avg} | {first} |")
    out += ["", "## Game by game", ""]
    for t in sorted(teams):
        out += [f"### {t}", "", "| Week | Opponent | Score | Line | Spread | Total (line) | O/U | First TD |",
                "|---|---|---|---|---|---|---|---|"]
        for r in teams[t]["log"]:
            line = "-" if r["line"] is None else f"{-r['line']:+g}"
            tl = "-" if r["total_line"] is None else f"{r['total']} ({r['total_line']:g})"
            ftd = {"us": "scored first", "them": "allowed first", "none": "no TD", None: "not on file"}[r["first_td"]]
            out.append(f"| {r['week']} | {'vs' if r['home'] else '@'} {r['opp']} | {r['score'][0]}-{r['score'][1]} | "
                       f"{line} | {r['cover'] or '-'} | {tl} | {r['ou'] or '-'} | {ftd} |")
        out.append("")
    return "\n".join(out)
