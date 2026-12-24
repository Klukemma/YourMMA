"""The first goal of a match and the players likeliest to score: the code
the two pre-registered tests measured (experiments/first_goal_test.py,
experiments/scorers_test.py) and the predict run ships where they passed -
the experiments import every function below, so the app runs the code that
was measured.

FIRST GOAL. From the score matrix the card already shows
(soccer_scores.shown_matrices: the market-implied matrix where the 1X2 and
the over/under 2.5 are priced, the model's own elsewhere) and the two
expected-goals rates behind it (lam for the home side, nu for the away):

    P(no goal)         = the matrix's 0-0
    P(home scores first) = (1 - P(no goal)) * lam / (lam + nu)
    P(away scores first) = (1 - P(no goal)) * nu / (lam + nu)

- two independent scoring rates, constant over the match: whichever goal
comes first is the home side's with chance lam / (lam + nu). The 0-0 is the
matrix's own (Dixon-Coles corrected), so "no goal" on the card is the same
number as its 0-0.

LIKELIEST SCORERS ("if he plays" - nothing here measures whether a player
will play). For a club's match, from its earlier league matches on file
(espn_goals: ESPN's scoring plays and line-ups), on days before the match:

  the club's history   its last WINDOW league matches with line-ups on file
                       (both seasons' leagues as ESPN files them; a promoted
                       club has only its matches in the league);
  the candidates       every player who took the field for the club in one
                       of its last RECENT matches in that history (a player
                       who left, or has been out for weeks, drops off);
  his share            his goals (own goals apart) over the club's goals
                       scored while he was on the pitch, shrunk towards his
                       position's share: (g + SHRINK * s_pos) / (G_on + SHRINK);
  his minutes          the mean of his minutes over his last LAST_APPS
                       appearances, as a fraction of 90;
  his chance           1 - exp(-share * lam_club * minutes): the club's
                       expected goals from the card's matrix, his share of
                       them while on the pitch, for as long as he usually is.

The two yardsticks the test scored it against:
  raw rate   (a + 0.5) / (n + 1): the share of his n appearances in the
             history in which he scored (a), smoothed;
  position   1 - exp(-s_pos * lam_club * minutes): every player of his
             position group the same share.

s_pos (POSITION_SHARE) is each position group's goals over the club goals
scored while its players were on the pitch, on the warm-up seasons (ESPN's
2019 and 2020) of the five leagues - fixed when the test was registered.
"""

import json
import math
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

OUTCOMES = ("home", "away", "none")

WINDOW = 38          # the club's last league matches read
RECENT = 3           # a candidate took the field in one of the club's last 3
LAST_APPS = 10       # his minutes: the mean over his last 10 appearances
SHRINK = 5.0         # club goals' worth of his position's share
FULL = 90            # a match's minutes; stoppage time counts as its minute
MIN_HISTORY = 5      # a club with fewer earlier matches on file gets no list
TOP = 3              # names a card lists per club

# Each position group's share of the club's goals while its players were on
# the pitch, on the warm-up seasons (ESPN's 2019 and 2020, the five leagues):
# measured when experiments/scorers_test.py was registered, never refitted.
POSITION_SHARE = {"D": 0.02916678352076731, "F": 0.2517235068025136, "G": 0.00030429049599350845,
                  "M": 0.08597467537704653, "U": 0.08836871877754922}

# ESPN's position abbreviations (a line-up's place, "CD-L", "AM-R", ...) by
# group; anything else (SUB, an empty one) is "U", read as the mean of all.
_GROUPS = (("G", ("G", "GK")),
           ("D", ("CD", "CB", "D", "LB", "RB", "LWB", "RWB", "SW", "WB")),
           ("M", ("CM", "DM", "AM", "LM", "RM", "M", "CDM", "CAM", "LAM", "RAM", "LCM", "RCM", "LDM", "RDM")),
           ("F", ("F", "CF", "ST", "S", "LW", "RW", "LF", "RF", "SS", "W", "LCF", "RCF")))


_WORDS = (("G", ("goalkeeper", "keeper")), ("D", ("defender", "back", "sweeper")),
          ("M", ("midfield",)), ("F", ("forward", "striker", "winger", "wing")))


def position_group(pos):
    """G D M F from ESPN's abbreviation ("CD-L") or its name ("Center
    Defender"); "U" for a substitute's place or none."""
    head = str(pos or "").upper().split("-")[0].strip()
    for g, names in _GROUPS:
        if head in names:
            return g
    low = str(pos or "").lower()
    for g, words in _WORDS:
        if any(w in low for w in words):
            return g
    return "U"


# ----------------------------------------------------------- the first goal

def first_goal(mats, lam, nu):
    """(n, 3): P(home scores first), P(away scores first), P(no goal), from
    score matrices (n, G+1, G+1) and the rates behind them; NaN rows where
    any is missing."""
    mats = np.asarray(mats, float)
    if mats.ndim == 2:
        mats = mats[None]
    lam = np.atleast_1d(np.asarray(lam, float))
    nu = np.atleast_1d(np.asarray(nu, float))
    p0 = mats[:, 0, 0]
    share = lam / (lam + nu)
    out = np.column_stack([(1 - p0) * share, (1 - p0) * (1 - share), p0])
    bad = ~np.isfinite(out).all(axis=1)
    out[bad] = np.nan
    return out


def outcome_index(first):
    return OUTCOMES.index(first)


# ----------------------------------------------------------- the clubs' history

def _num(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _minute(g):
    """A goal's minute as a number (stoppage time counts as its minute)."""
    m = str(g.get("minute") or "").split("+")[0]
    if m.isdigit():
        return int(m)
    return int(g["sec"] // 60) + 1 if g.get("sec") is not None else None


def club_matches(matches, players, decode):
    """{(league, club id): [match, ...]} in kickoff order, each match a dict:
    kickoff (str), day (YYYY-MM-DD), event_id, goals (the minutes of the
    club's goals, own goals for it included), apps ({athlete: (on, off,
    goals, pos)}). Only matches whose scoring plays add up to the score
    (goals_ok) and that have line-ups. `decode`: espn_goals.decode_goals."""
    by_event = defaultdict(lambda: defaultdict(dict))
    for p in players:
        on = _num(p.get("on"))
        off = _num(p.get("off"))
        by_event[str(p["event_id"])][str(p["team_id"])][str(p["athlete_id"])] = (
            0 if on is None else on, FULL if off is None else min(off, FULL), _num(p.get("goals")) or 0, p.get("pos") or "")
    out = defaultdict(list)
    for m in matches:
        if str(m.get("goals_ok")) not in ("True", "true", "1"):
            continue
        ev = str(m["event_id"])
        if ev not in by_event:
            continue
        goals = decode(m.get("goals"))
        for side in ("home_id", "away_id"):
            club = str(m[side])
            apps = by_event[ev].get(club)
            if not apps:
                continue
            mins = [x for x in (_minute(g) for g in goals if g["team"] == club) if x is not None]
            out[(m.get("league"), club)].append({"kickoff": str(m["kickoff_utc"]), "day": str(m["kickoff_utc"])[:10],
                                                 "event_id": ev, "goals": mins, "apps": apps})
    for k in out:
        out[k].sort(key=lambda r: (r["kickoff"], r["event_id"]))
    return dict(out)


def on_pitch(goal_minutes, on, off):
    """The club's goals scored while a player was on: after the minute he
    came on (from the start for a starter) up to the minute he went off."""
    return sum(1 for x in goal_minutes if (on < x or on == 0) and x <= off)


def history_before(club_list, day, window=WINDOW):
    """The club's last `window` matches on days before `day` (YYYY-MM-DD):
    point in time, a day's own matches never count."""
    days = [r["day"] for r in club_list]
    i = bisect_left(days, day)
    return club_list[max(0, i - window):i]


def candidates(hist, recent=RECENT, last_apps=LAST_APPS):
    """{athlete: stats} for every player who took the field in one of the
    last `recent` matches of `hist`: n appearances, a (appearances with a
    goal), g (goals), g_on (the club's goals while he was on), minutes
    (mean over his last `last_apps` appearances, /90), pos (his group: the
    most frequent of his positions)."""
    want = set()
    for r in hist[-recent:]:
        want |= set(r["apps"])
    out = {}
    for aid in want:
        n = a = g = g_on = 0
        mins, pos = [], defaultdict(int)
        for r in hist:
            if aid not in r["apps"]:
                continue
            on, off, goals, p = r["apps"][aid]
            n += 1
            g += goals
            a += goals > 0
            g_on += max(goals, on_pitch(r["goals"], on, off))
            mins.append(max(0, off - on))
            pos[position_group(p)] += 1
        if not n:
            continue
        named = {k: v for k, v in pos.items() if k != "U"}
        group = max(sorted(named), key=lambda k: named[k]) if named else "U"
        last = mins[-last_apps:]
        out[aid] = {"n": n, "a": a, "g": g, "g_on": g_on, "minutes": sum(last) / len(last) / FULL, "pos": group}
    return out


def share_of(pos, shares=None):
    shares = POSITION_SHARE if shares is None else shares
    if not shares:
        raise ValueError("no position shares: POSITION_SHARE is set when the scorers test is registered")
    return shares.get(pos, shares.get("U"))


def chances(c, lam_club, shares=None, shrink=SHRINK):
    """The three forecasts for one candidate `c` (candidates()) in a match
    where his club's expected goals are lam_club: {"share": the shipped
    chance, "raw": raw rate, "position": position share}."""
    s_pos = share_of(c["pos"], shares)
    share = (c["g"] + shrink * s_pos) / (c["g_on"] + shrink)
    return {"share": 1 - math.exp(-share * lam_club * c["minutes"]),
            "raw": (c["a"] + 0.5) / (c["n"] + 1),
            "position": 1 - math.exp(-s_pos * lam_club * c["minutes"])}


def position_shares(club_hist):
    """s_pos per group (and "U": all groups together) from whole histories:
    {(league, club): [match, ...]} (club_matches) - each group's goals over
    the club goals scored while its players were on the pitch."""
    g, on = defaultdict(int), defaultdict(int)
    for rows in club_hist.values():
        for r in rows:
            for aid, (a_on, a_off, goals, p) in r["apps"].items():
                grp = position_group(p)
                g[grp] += goals
                on[grp] += max(goals, on_pitch(r["goals"], a_on, a_off))
    out = {k: g[k] / on[k] for k in sorted(on) if on[k]}
    out["U"] = sum(g.values()) / max(1, sum(on.values()))
    return out


def likeliest(club_list, day, lam_club, names, top=TOP, shares=None):
    """The app's list for one club in a match on `day`: up to `top`
    candidates by their chance (if he plays), each {"id", "name", "p",
    "goals", "apps", "pos"} - goals and appearances in the history read;
    None where the club has fewer than MIN_HISTORY earlier matches on file."""
    hist = history_before(club_list, day)
    if len(hist) < MIN_HISTORY or lam_club is None or not np.isfinite(lam_club):
        return None
    cands = candidates(hist)
    rows = []
    for aid, c in cands.items():
        p = chances(c, lam_club, shares)["share"]
        rows.append({"id": aid, "name": names.get(aid) or None, "p": round(p, 4), "goals": c["g"], "apps": c["n"],
                     "pos": c["pos"]})
    rows.sort(key=lambda r: (-r["p"], r["id"]))
    return rows[:top]


# ----------------------------------------------------------- the predict run

EXPERIMENTS = Path(__file__).resolve().parent / "experiments"
FIRST_GOAL_TEST = EXPERIMENTS / "first_goal_test.json"
SCORERS_TEST = EXPERIMENTS / "scorers_test.json"
SCORERS_V2_TEST = EXPERIMENTS / "scorers_v2_test.json"
V2_FIRST_SEASON = 2019       # the second plan read every ESPN season on file from this one
# Which arm of the first-goal test a card's matrix is: soccer_scores' source.
ARM_OF_SOURCE = {"market": "K", "model": "M"}


def _read(path):
    try:
        return json.loads(Path(path).read_text()), None
    except FileNotFoundError:
        return None, "the test has not been run"
    except (OSError, ValueError) as err:
        return None, f"its result could not be read ({err.__class__.__name__})"


def _scorers_v2_block(r, first_plan):
    ch = r.get("chosen") or {}
    return {"test": "soccer/engine/experiments/scorers_v2_test.py", "plan": 2,
            "registered_at": r.get("plan_registered_at"), "run_at": r.get("generated"),
            "verdict": r.get("verdict"), "passed": r.get("verdict") == "PASS", "rows": r.get("rows"),
            "log_loss": r.get("log_loss"), "differences": r.get("differences"),
            "listed_top3": r.get("listed_top3"), "calibration": r.get("calibration"),
            "by_league": r.get("by_league"), "by_season": r.get("by_season"),
            "method": {"kappa": ch.get("kappa"), "half_life": ch.get("half_life"),
                       "penalties_apart": ch.get("penalties_apart")},
            "seasons": SEASONS_TEXT["scorers_v2"], "leagues": list(LEAGUES_MEASURED),
            "first_plan": first_plan}


def measured(first=None, scorers=None, scorers_v2=None):
    """matches.json's goals_measured: each test's verdict and the numbers a
    card prints beside its number, read from the result files; a test not
    run, or unreadable, is {"missing_reason"} and ships nothing. The
    scorers' block is the second plan's where its result is on file, with
    the first plan's record kept inside it (first_plan)."""
    out = {}
    first, scorers = first or FIRST_GOAL_TEST, scorers or SCORERS_TEST
    scorers_v2 = scorers_v2 or SCORERS_V2_TEST
    r, why = _read(first)
    if r is None:
        out["first_goal"] = {"missing_reason": why}
    else:
        arms = {}
        for k, v in (r.get("arms") or {}).items():
            cal = ((r.get("calibration") or {}).get(k) or {})
            arms[k] = {"passed": bool(v.get("passed")), "n": v.get("n"), "log_loss": v.get("log_loss"),
                       "log_loss_constant": v.get("log_loss_constant"), "mean": v.get("mean"), "lo": v.get("lo"),
                       "hi": v.get("hi"),
                       "in_the_large": {o: (cal.get(o) or {}).get("in_the_large") for o in OUTCOMES}}
        out["first_goal"] = {"test": "soccer/engine/experiments/first_goal_test.py",
                             "registered_at": r.get("plan_registered_at"), "run_at": r.get("generated"),
                             "verdict": r.get("verdict"), "arms": arms, "seasons": SEASONS_TEXT["first_goal"],
                             "leagues": list(LEAGUES_MEASURED)}
    r, why = _read(scorers)
    if r is None:
        out["scorers"] = {"missing_reason": why}
    else:
        out["scorers"] = {"test": "soccer/engine/experiments/scorers_test.py",
                          "registered_at": r.get("plan_registered_at"), "run_at": r.get("generated"),
                          "verdict": r.get("verdict"), "passed": r.get("verdict") == "PASS", "rows": r.get("rows"),
                          "log_loss": r.get("log_loss"), "differences": r.get("differences"),
                          "listed_top3": r.get("listed_top3"), "calibration": r.get("calibration"),
                          "seasons": SEASONS_TEXT["scorers"], "leagues": list(LEAGUES_MEASURED)}
    r, _ = _read(scorers_v2)
    if r is not None:
        out["scorers"] = _scorers_v2_block(r, out["scorers"])
    return out


# The leagues and seasons the two tests judged (their plans).
LEAGUES_MEASURED = ("E0", "SP1", "I1", "D1", "F1")
SEASONS_TEXT = {"first_goal": "2020-21 to 2025-26", "scorers": "2021-22 to 2025-26",
                "scorers_v2": "2023-24 to 2025-26"}


def _ships_first_goal(block, source):
    arm = ARM_OF_SOURCE.get(source)
    return bool(arm and ((block.get("arms") or {}).get(arm) or {}).get("passed"))


def attach(entries, frame, walked, refresh=False, log=print, root=None, results=None, feed_path=None):
    """The predict run's step, after the picks are logged and locked: on
    each card of a measured league still open (not locked - a locked card
    shows the pick as logged, and these numbers were never logged), the
    first goal from its shown matrix where the test passed for that
    matrix's source, and each club's likeliest scorers where that test
    passed. refresh: ask ESPN for the summaries of the feeds' new finals
    first (espn_goals.refresh). Returns goals_measured; never fails the run."""
    import espn_goals as eg
    import soccer_feed as sfeed
    block = measured(**(results or {}))
    try:
        if refresh:
            n = eg.refresh(feed_path, log=log, root=root)
            log(f"   goals: {n} ESPN summaries asked")
        fg, sc = block.get("first_goal") or {}, block.get("scorers") or {}
        idx, mats, info = walked
        k_of = {mid: k for k, mid in enumerate(frame.loc[idx, "match_id"])}
        lam, nu = info["lam"].to_numpy(float), info["nu"].to_numpy(float)
        src = info["source"].to_numpy()
        open_ = [e for e in entries if not e.get("locked") and e.get("league") in LEAGUES_MEASURED
                 and e.get("match_id") in k_of]
        shown = 0
        for e in open_:
            k = k_of[e["match_id"]]
            s = src[k] if isinstance(src[k], str) else None
            if s and _ships_first_goal(fg, s):
                p = first_goal(mats[k], lam[k], nu[k])[0]
                if np.isfinite(p).all():
                    e["first_goal"] = {"home": float(p[0]), "away": float(p[1]), "none": float(p[2]), "source": s}
                    shown += 1
        listed = 0
        if sc.get("passed") and sc.get("plan") == 2:
            listed = v2_attach(open_, frame, walked, k_of, root=root,
                               result=_read((results or {}).get("scorers_v2") or SCORERS_V2_TEST)[0])
        elif sc.get("passed") and POSITION_SHARE:
            seasons = sorted({int(e["season"]) for e in open_})
            ms, ps = eg.load(LEAGUES_MEASURED, sorted({y for s in seasons for y in (s - 1, s)}), root)
            clubs = club_matches(ms, ps, eg.decode_goals)
            names = {}
            for code in LEAGUES_MEASURED:
                names.update(eg.read_names(eg.slug_of(code), root))
            for e in open_:
                k = k_of[e["match_id"]]
                if not isinstance(src[k], str):
                    continue
                inv = {v[1]: tid for tid, v in sfeed.ESPN_CLUBS.get(e["league"], {}).items()}
                lists = {}
                for side, key, rate in (("home", "home_key", lam[k]), ("away", "away_key", nu[k])):
                    tid = inv.get(e.get(key))
                    lst = clubs.get((e["league"], tid)) if tid else None
                    lists[side] = likeliest(lst, str(e["kickoff"])[:10], rate, names) if lst else None
                if lists["home"] or lists["away"]:
                    e["scorers"] = dict(lists, source=src[k])
                    listed += 1
        log(f"   goals: first goal on {shown} open cards, likeliest scorers on {listed}")
    except Exception as err:                       # noqa: BLE001 - the cards stand without them
        log(f"   goals: not added ({err.__class__.__name__}: {str(err)[:200]})")
    return block


# ------------------------------------------------- the second plan, as measured

def v2_side(lst, day, lam_club, tl, pen_a, pen_t, club, result, names, top=TOP):
    """One club's list by the second plan's forecast (scorers_v2_test, run
    once and passed): up to `top` candidates by their chance if he plays,
    each {"id", "name", "p", "goals", "apps", "pos"}; None where the club
    has fewer than MIN_HISTORY earlier matches on file or no expected goals.
    Built row by row with the experiment's own functions."""
    from experiments import scorers_v2_test as sv2
    hist = history_before(lst or [], day)
    if len(hist) < MIN_HISTORY or lam_club is None or not np.isfinite(lam_club):
        return None
    ch, pri = result["chosen"], result["warm_priors"]
    H = ch["half_life"]
    cands = candidates(hist)
    club_pen = sum(pen_t.get((h["event_id"], club), 0) for h in hist)
    dn = sv2._day_num(day)
    rows = []
    for aid, c in cands.items():
        mine = sum(pen_a.get((h["event_id"], aid), 0) for h in hist if aid in h["apps"])
        g, gn, x = sv2._decayed(tl[aid], dn, (H,))[H] if aid in tl else (0.0, 0.0, 0.0)
        rows.append({"id": aid, "pos": c["pos"], "lam": float(lam_club), "minutes": c["minutes"],
                     "t_pen": mine / (club_pen + 1), f"g_{H}": g, f"gn_{H}": gn, f"x_{H}": x,
                     "goals": c["g"], "apps": c["n"]})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["p"] = sv2.recal(sv2.chance(df, ch["kappa"], H, ch["penalties_apart"], pri), (ch["a"], ch["b"]))
    df = df.sort_values(["p", "id"], ascending=[False, True]).head(top)
    return [{"id": r.id, "name": names.get(r.id) or None, "p": round(float(r.p), 4), "goals": int(r.goals),
             "apps": int(r.apps), "pos": r.pos} for r in df.itertuples()]


def v2_attach(open_, frame, walked, k_of, root=None, result=None, log=print):
    """Each open card's two lists by the second plan; returns how many cards
    got one."""
    import espn_goals as eg
    import soccer_feed as sfeed
    from experiments import scorers_v2_test as sv2
    if not open_ or not result:
        return 0
    seasons = tuple(range(V2_FIRST_SEASON, max(int(e["season"]) for e in open_) + 1))
    ms, ps = eg.load(LEAGUES_MEASURED, seasons, root)
    clubs = club_matches(ms, ps, eg.decode_goals)
    lam_of, _, _ = sv2.lam_by_club(seasons, frame=frame, walked=walked, root=root, log=lambda *a: None)
    pen_a, pen_t = sv2.penalties(ms)
    tl = sv2.timelines(clubs, lam_of, pen_a)
    names = {}
    for code in LEAGUES_MEASURED:
        names.update(eg.read_names(eg.slug_of(code), root))
    idx, mats, info = walked
    lam, nu = info["lam"].to_numpy(float), info["nu"].to_numpy(float)
    src = info["source"].to_numpy()
    listed = 0
    for e in open_:
        k = k_of[e["match_id"]]
        if not isinstance(src[k], str):
            continue
        inv = {v[1]: tid for tid, v in sfeed.ESPN_CLUBS.get(e["league"], {}).items()}
        lists = {}
        for side, key, rate in (("home", "home_key", lam[k]), ("away", "away_key", nu[k])):
            tid = inv.get(e.get(key))
            lst = clubs.get((e["league"], tid)) if tid else None
            lists[side] = v2_side(lst, str(e["kickoff"])[:10], rate, tl, pen_a, pen_t, tid, result, names) \
                if lst else None
        if lists["home"] or lists["away"]:
            e["scorers"] = dict(lists, source=src[k])
            listed += 1
    return listed
