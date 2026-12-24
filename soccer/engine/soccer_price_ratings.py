"""Club ratings read off the betting market's prices of earlier matches - the
chances for a match whose own price is not posted yet.

THE IDEA. Between football-data.co.uk's postings a match has no price, and
the app's pick is the model alone (the shots-based ratings), which reads
only results and shots. The market's prices of each club's EARLIER matches
carry what the market knew then - injuries, form, transfers, who is good -
in one number per match. This module keeps one rating per club and league,
moved after each priced match toward the strength gap its price implied,
and turns the gap for a new match into home / draw / away.

THE PRICE OF A PLAYED MATCH. The closing average where all three were
posted, else the pre-match average (bookmakers' cut removed in proportion);
a match with neither moves nothing. Read as an ordered logit:
    mu = (logit p_home - logit p_away) / 2      (how much stronger the home side)
    c  = -(logit p_home + logit p_away) / 2     (how likely a draw)

THE RATINGS, walked day by day (a day's matches are predicted before any of
them moves a rating):
    expected mu = h_l + R_home - R_away
    e = mu - expected mu, after each priced match with a result:
      R_home += k_home e    R_away -= k_away e    h_l += KH e
    k_i = min(K_CAP, k (1 + exp(-n_i / 3))), n_i the club's priced matches
    in the league this season (a new season's first matches move more).
  A club's first match of a league's new season:
    rated in this league before   R = ref + (1 - shrink) (R - ref)
    new to it                     R = ref + offset(kind)
  ref is the league's mean rating over its clubs of its previous season;
  kind is "up" (its latest other league of the same country is a lower
  division), "down" (a higher one) or "new"; offset(kind) is the mean, over
  every earlier newcomer of that kind in any league, of its rating less ref
  after its NEWCOMER_AFTER-th priced match - measured as the walk goes, so
  point in time (DEFAULT_OFFSET until MIN_OFFSETS are on file).
  The league's draw level c_l is an exponentially weighted mean of its
  priced matches' c (weight KC).
  Rest: days since each club's previous match in any league on file,
  capped at REST_CAP (REST_CAP when none).

THE CHANCES. An ordered logit, refitted on 1 January and 1 July on every
match dated before the refit with a rating and a result (a league's first
season on file only warms up):
    location  m = b1 * (h_l + R_home - R_away) [+ b2 * shots mu] [+ b3 * rest gap]
    cut       c = g0 + g1 * c_l
    p_home = sigma(m - c), p_away = sigma(-c - m), p_draw the rest
  shots mu is the model alone's own (logit p_home - logit p_away) / 2; the
  rest gap (min(rest_home, 14) - min(rest_away, 14)) / 7.

POINT IN TIME. A match on day D reads ratings moved only by matches on
days before D, and a fit on matches dated before its refit date.
Deterministic.
"""

import math
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import soccer_backtest as bt
import soccer_data as sd

KH = 0.01
KC = 0.01
K_CAP = 0.5
H0 = 0.35
REST_CAP = 14
NEWCOMER_AFTER = 8
MIN_OFFSETS = 10
DEFAULT_OFFSET = {"up": -0.25, "down": 0.15, "new": -0.25}
REFIT_MONTHS = (1, 7)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def rating_price(frame):
    """The no-vig price a played match moves the ratings by: the closing
    average where all three were posted, else the pre-match average."""
    close = bt.no_vig(frame, "close")
    pre = bt.no_vig(frame, "pre")
    has_close = close.notna().all(axis=1)
    return close.where(has_close, pre)


def _tiers():
    return {code: (meta.country, meta.tier) for code, meta in sd.ALL_LEAGUES.items()}


def walk(frame, k, shrink, q=None):
    """Per row of `frame` (every league): s_hat (h_l + R_home - R_away before
    the day), c_l, rest_home, rest_away, n_home, n_away, the price's mu and c.
    Rows of a day are read before that day moves anything."""
    q = rating_price(frame) if q is None else q
    lh, la = _logit(q["p_h"].to_numpy(float)), _logit(q["p_a"].to_numpy(float))
    priced = q.notna().all(axis=1).to_numpy()
    mu_mkt = (lh - la) / 2
    c_mkt = -(lh + la) / 2
    day = pd.to_datetime(frame["date"]).dt.normalize()
    order = np.lexsort((frame["match_id"].astype(str).to_numpy(), day.to_numpy()))
    tiers = _tiers()
    leagues = frame["league"].to_numpy()
    seasons = frame["season"].to_numpy()
    homes, aways = frame["home"].to_numpy(), frame["away"].to_numpy()
    results = frame["result"].to_numpy()
    days = day.to_numpy()

    R = {}                                   # (league, club) -> rating
    last_season = {}                         # (league, club) -> season
    last_league = {}                         # club -> (league, season) most recent
    n_season = defaultdict(int)              # (league, club, season) -> priced matches
    joined = {}                              # (league, club, season) -> (kind, ref)
    h = {}
    c_l = {}
    ref = {}                                 # (league, season) -> ref
    seen_season = defaultdict(set)           # (league, season) -> clubs
    last_day = {}
    offsets = {"up": [], "down": [], "new": []}

    out = np.full((len(frame), 8), np.nan)

    def offset(kind):
        xs = offsets[kind]
        return float(np.mean(xs)) if len(xs) >= MIN_OFFSETS else DEFAULT_OFFSET[kind]

    def league_ref(lg, s):
        key = (lg, s)
        if key not in ref:
            prev = [x for x in seen_season if x[0] == lg and x[1] < s]
            if prev:
                ps = max(prev)
                vals = [R[(lg, t)] for t in seen_season[ps] if (lg, t) in R]
                ref[key] = float(np.mean(vals)) if vals else 0.0
            else:
                ref[key] = 0.0
        return ref[key]

    def enter(lg, s, club):
        key = (lg, club)
        if last_season.get(key) == s:
            return
        r0 = league_ref(lg, s)
        if key in R:
            R[key] = r0 + (1 - shrink) * (R[key] - r0)
            joined[(lg, club, s)] = None
        else:
            kind = "new"
            prev = last_league.get(club)
            if prev is not None and prev[0] != lg:
                c0, t0 = tiers.get(prev[0], (None, None))
                c1, t1 = tiers.get(lg, (None, None))
                if c0 == c1 and t0 is not None and t1 is not None and t0 != t1:
                    kind = "up" if t0 > t1 else "down"
            R[key] = r0 + offset(kind)
            joined[(lg, club, s)] = (kind, r0)
        last_season[key] = s
        seen_season[(lg, s)].add(club)

    i = 0
    n = len(order)
    while i < n:
        j = i
        d = days[order[i]]
        while j < n and days[order[j]] == d:
            j += 1
        block = order[i:j]
        for r in block:                     # read
            lg, s, a, b = leagues[r], seasons[r], homes[r], aways[r]
            enter(lg, s, a)
            enter(lg, s, b)
            hl = h.get(lg, H0)
            rest_a = (d - last_day[a]) / np.timedelta64(1, "D") if a in last_day else REST_CAP
            rest_b = (d - last_day[b]) / np.timedelta64(1, "D") if b in last_day else REST_CAP
            out[r] = (hl + R[(lg, a)] - R[(lg, b)], c_l.get(lg, np.nan), rest_a, rest_b,
                      n_season[(lg, a, s)], n_season[(lg, b, s)], mu_mkt[r], c_mkt[r])
        for r in block:                     # move
            lg, s, a, b = leagues[r], seasons[r], homes[r], aways[r]
            if results[r] in ("H", "D", "A"):
                last_day[a] = d
                last_day[b] = d
                last_league[a] = (lg, s)
                last_league[b] = (lg, s)
            if not priced[r] or results[r] not in ("H", "D", "A"):
                continue
            hl = h.get(lg, H0)
            e = mu_mkt[r] - (hl + R[(lg, a)] - R[(lg, b)])
            for club, sign in ((a, 1.0), (b, -1.0)):
                nn = n_season[(lg, club, s)]
                kk = min(K_CAP, k * (1 + math.exp(-nn / 3)))
                R[(lg, club)] += sign * kk * e
                n_season[(lg, club, s)] = nn + 1
                info = joined.get((lg, club, s))
                if info is not None and nn + 1 == NEWCOMER_AFTER:
                    offsets[info[0]].append(R[(lg, club)] - info[1])
            h[lg] = hl + KH * e
            c_l[lg] = c_mkt[r] if lg not in c_l else c_l[lg] + KC * (c_mkt[r] - c_l[lg])
        i = j
    cols = ["s_hat", "c_l", "rest_home", "rest_away", "n_home", "n_away", "mu_mkt", "c_mkt"]
    return pd.DataFrame(out, index=frame.index, columns=cols)


def design(w, preds=None, blend=False, rest=False):
    """(location features X, c_l) of every row; NaN where one is missing."""
    cols = [w["s_hat"].to_numpy(float)]
    if blend:
        cols.append((_logit(preds["p_h"].to_numpy(float)) - _logit(preds["p_a"].to_numpy(float))) / 2)
    if rest:
        cols.append((np.minimum(w["rest_home"], REST_CAP) - np.minimum(w["rest_away"], REST_CAP)).to_numpy(float) / 7)
    return np.column_stack(cols), w["c_l"].to_numpy(float)


def _probs(theta, X, cl):
    m = X @ theta[:X.shape[1]]
    c = theta[X.shape[1]] + theta[X.shape[1] + 1] * cl
    ph = 1 / (1 + np.exp(-(m - c)))
    pa = 1 / (1 + np.exp(-(-c - m)))
    pd_ = np.clip(1 - ph - pa, 1e-9, 1)
    p = np.column_stack([ph, pd_, pa])
    return p / p.sum(axis=1, keepdims=True)


def fit(X, cl, y, x0=None):
    """Maximum likelihood (b..., g0, g1) of the ordered logit; y in 0, 1, 2
    (home, draw, away). x0: where to start (the previous refit's)."""
    def nll(theta):
        p = _probs(theta, X, cl)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
    if x0 is None:
        x0 = np.r_[np.ones(X.shape[1]) / X.shape[1], 0.0, 1.0]
    res = minimize(nll, x0, method="L-BFGS-B", options={"maxiter": 500, "gtol": 1e-9})
    return res.x


def refit_dates(dates):
    lo, hi = pd.Timestamp(dates.min()), pd.Timestamp(dates.max())
    out = []
    for yr in range(lo.year, hi.year + 2):
        for mo in REFIT_MONTHS:
            t = pd.Timestamp(yr, mo, 1)
            if lo < t <= hi + pd.Timedelta(days=200):
                out.append(t)
    return out


def chances(frame, w, preds=None, blend=False, rest=False, warm=None):
    """Walk-forward home / draw / away (n x 3, NaN before the first fit or
    where a feature is missing) and {refit date: theta}. warm: rows never
    fitted on (a league's first season on file)."""
    X, cl = design(w, preds, blend, rest)
    y = frame["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    dates = pd.to_datetime(frame["date"]).to_numpy()
    ok = np.isfinite(X).all(axis=1) & np.isfinite(cl)
    usable = ok & ~pd.isna(y)
    if warm is not None:
        usable &= ~np.asarray(warm)
    out = np.full((len(frame), 3), np.nan)
    thetas = {}
    theta = None
    cuts = refit_dates(pd.Series(dates))
    for t0, t1 in zip(cuts, cuts[1:] + [pd.Timestamp("2100-01-01")]):
        tr = usable & (dates < np.datetime64(t0))
        if tr.sum() < 2000:
            continue
        theta = fit(X[tr], cl[tr], y[tr].astype(int), theta)
        thetas[t0.strftime("%Y-%m-%d")] = [float(v) for v in theta]
        rows = ok & (dates >= np.datetime64(t0)) & (dates < np.datetime64(t1))
        if rows.any():
            out[rows] = _probs(theta, X[rows], cl[rows])
    return out, thetas


def first_seasons(frame):
    """True on each league's first season on file (warm-up)."""
    first = frame.groupby("league")["season"].transform("min")
    return (frame["season"] == first).to_numpy()
