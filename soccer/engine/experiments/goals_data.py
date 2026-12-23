"""The inputs both goal tests read (experiments/first_goal_test.py,
experiments/scorers_test.py): ESPN's stored matches (espn_goals) joined to
football-data.co.uk's, and each match's score matrix as the app shows it.

THE JOIN. ESPN names a club by its team id, football-data.co.uk by its own
name. soccer_feed.ESPN_CLUBS maps this season's clubs; a club of an earlier
season that has left the league is mapped by its matches: within a
league-season, an ESPN final and a football-data.co.uk result on the same
UTC day with the same score are a candidate pair where that pair is the only
one that day; each ESPN club id takes the football-data.co.uk name it sits
on the same side of in at least MIN_VOTES such pairs and in at least
MIN_AGREE of them, one name per id, never against ESPN_CLUBS. A match then
joins where both clubs are mapped, the day is the same or one either side,
and the score agrees; everything else is left out and counted
(join_report).

THE MATRIX. The production code, as the predict run calls it: the model
over every league (soccer_model.predict, soccer_leagues.MODEL_LEAGUES), the
pick as shipped (soccer_model.shipped_pick) and the shown score matrix
(soccer_scores.walk) of the top five - the market-implied matrix (K) where
the 1X2 and the over/under 2.5 are priced, the model's own (M) elsewhere -
and, beside it, the model's own matrix for every match.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import espn_goals as eg                  # noqa: E402
import soccer_data as sd                 # noqa: E402

MIN_VOTES = 3
MIN_AGREE = 0.8


def espn_frame(codes=eg.LEAGUES, seasons=None, root=eg.OUT):
    """ESPN's stored matches and line-up rows: (matches DataFrame, player
    rows list)."""
    ms, ps = eg.load(codes, seasons, root)
    m = pd.DataFrame(ms)
    if len(m):
        m["kickoff"] = pd.to_datetime(m["kickoff_utc"], utc=True).dt.tz_localize(None)
        m["day"] = m["kickoff"].dt.strftime("%Y-%m-%d")
        for c in ("hg", "ag"):
            m[c] = pd.to_numeric(m[c], errors="coerce")
        m["first"] = [eg.first_goal(r) for r in ms]
    return m, ps


def club_map(espn, fd, known=None):
    """{ESPN team id: football-data.co.uk name} for one league's matches
    (the module's notes). espn: ESPN matches (day, home_id, away_id, hg,
    ag); fd: football-data.co.uk's (date, kickoff, home, away, hg, ag)."""
    known = dict(known or {})
    fd = fd[fd["hg"].notna()]
    fd_day = fd["kickoff"].dt.strftime("%Y-%m-%d")
    by = defaultdict(list)
    for (d, h, a, x, y) in zip(fd_day, fd["home"], fd["away"], fd["hg"].astype(int), fd["ag"].astype(int)):
        by[(d, x, y)].append((h, a))
    votes = defaultdict(Counter)
    for r in espn.itertuples():
        if pd.isna(r.hg) or pd.isna(r.ag):
            continue
        got = by.get((r.day, int(r.hg), int(r.ag)), [])
        if len(got) != 1:
            continue
        h, a = got[0]
        votes[str(r.home_id)][h] += 1
        votes[str(r.away_id)][a] += 1
    out = dict(known)
    taken = set(known.values())
    ranked = []
    for tid, c in votes.items():
        name, n = c.most_common(1)[0]
        tot = sum(c.values())
        if tid not in known and n >= MIN_VOTES and n / tot >= MIN_AGREE:
            ranked.append((-n, tid, name))
    for _, tid, name in sorted(ranked):
        if name not in taken:
            out[tid] = name
            taken.add(name)
    return out


def join(espn, fd_all, leagues=eg.LEAGUES):
    """ESPN matches -> football-data.co.uk index: a DataFrame of the ESPN
    matches that joined, with column fd (the frame's index label), and a
    report {league: {espn, joined, unmapped, no_match, score_differs}}."""
    import soccer_feed as sfeed
    rows, report = [], {}
    for code in leagues:
        e = espn[espn["league"] == code]
        f = fd_all[fd_all["league"] == code]
        known = {tid: v[1] for tid, v in sfeed.ESPN_CLUBS.get(code, {}).items()}
        cmap = {}
        for s in sorted(e["season"].unique()):
            cmap.update(club_map(e[e["season"] == s], f[f["season"] == s], known))
        f_day = f["kickoff"].dt.strftime("%Y-%m-%d")
        index = defaultdict(list)
        for i, d, h, a in zip(f.index, f_day, f["home"], f["away"]):
            index[(h, a)].append((d, i))
        rep = Counter()
        for r in e.itertuples():
            rep["espn"] += 1
            h, a = cmap.get(str(r.home_id)), cmap.get(str(r.away_id))
            if h is None or a is None:
                rep["unmapped"] += 1
                continue
            day = pd.Timestamp(r.day)
            near = [i for d, i in index.get((h, a), []) if abs((pd.Timestamp(d) - day).days) <= 1]
            if len(near) != 1:
                rep["no_match"] += 1
                continue
            i = near[0]
            if (f.at[i, "hg"], f.at[i, "ag"]) != (r.hg, r.ag):
                rep["score_differs"] += 1
                continue
            rep["joined"] += 1
            rows.append({"event_id": r.event_id, "fd": i})
        report[code] = dict(rep)
    j = pd.DataFrame(rows, columns=["event_id", "fd"])
    return espn.merge(j, on="event_id", how="inner"), report


def matrices(frame, log=print):
    """The production walk on `frame` (every league, soccer_data.load_matches
    (leagues="all")): (walk index, shown matrices, walk info, model-own
    matrices for those rows, preds)."""
    import soccer_backtest as bt
    import soccer_leagues as slg
    import soccer_model as smod
    import soccer_scores as ssc
    log("   the model over every league")
    preds = smod.predict(frame, leagues=slg.MODEL_LEAGUES)
    log("   the pick and the shown matrices of the top five")
    pick, _ = smod.shipped_pick(frame, preds, list(sd.TOP))
    idx, mats, info = ssc.walk(frame, preds, pick, bt.no_vig_total(frame), leagues=list(sd.TOP))
    own = ssc.dc_matrix(preds.loc[idx, "lam"].to_numpy(float), preds.loc[idx, "nu"].to_numpy(float),
                        preds.loc[idx, "rho"].to_numpy(float))
    return idx, mats, info, own, preds


def week(dates):
    d = pd.to_datetime(pd.Series(list(dates)))
    return (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d").to_numpy()


def bootstrap(d, groups, reps=2000, seed=20261223, z=1.959964):
    """Mean of d, its week-clustered standard error and a cluster-bootstrap
    95% interval (percentile, resampling whole weeks)."""
    d = np.asarray(d, float)
    groups = np.asarray(groups)
    n = len(d)
    if n == 0:
        return {"n": 0, "weeks": 0, "mean": None, "se": None, "lo": None, "hi": None}
    keys, inv = np.unique(groups, return_inverse=True)
    G = len(keys)
    sums = np.bincount(inv, weights=d, minlength=G)
    cnts = np.bincount(inv, minlength=G).astype(float)
    mean = float(d.mean())
    resid = np.bincount(inv, weights=d - mean, minlength=G)
    se = float(np.sqrt((resid ** 2).sum() * G / (G - 1)) / n) if G > 1 else None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(reps, G))
    means = sums[draws].sum(axis=1) / cnts[draws].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"n": n, "weeks": G, "mean": mean, "se": se, "lo": float(lo), "hi": float(hi),
            "lo_se": None if se is None else mean - z * se, "hi_se": None if se is None else mean + z * se}
