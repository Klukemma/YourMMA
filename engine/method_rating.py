"""D1-14: a TrueSkill replay whose update is weighted by how a fight was won.

ratings.rate_1v1 moves a rating exactly as far after a split decision as
after a first-round knockout: it sees win or loss. Here each update's mean
step and its variance reduction are scaled by a weight for the kind of win:

    r1         a finish (KO/TKO, submission, stoppage) in round 1
    later      a finish in a later round
    unanimous  a unanimous decision (and a decisive result of no other
               kind: a disqualification, a decision of unrecorded kind)
    majority   a majority decision
    split      a split decision

in that order, largest first: r1 >= later >= unanimous >= majority >= split.
The weights are built from five non-negative steps (split = s1, majority =
s1 + s2, ...), so the order holds by construction. With every weight 1 this
is ratings.replay exactly (tests/test_method_rating.py).

Nothing here reads a fight's result before the fight: the pre-fight rating
of a bout is the state after every earlier bout, as in ratings.replay.
"""
import math

import numpy as np
import pandas as pd

import ratings

KINDS = ("split", "majority", "unanimous", "later", "r1")


def kind_of(method, finish_round):
    """Which weight a decisive result takes."""
    m = str(method or "").lower()
    if "split" in m or "s-dec" in m:
        return "split"
    if "majority" in m or "m-dec" in m:
        return "majority"
    if "unanimous" in m or "u-dec" in m or "decision" in m:
        return "unanimous"
    if any(k in m for k in ("ko", "tko", "sub", "doctor", "could not continue", "cnc")):
        try:
            return "r1" if int(finish_round) == 1 else "later"
        except (TypeError, ValueError):
            return "later"
    return "unanimous"


def weights_from_steps(steps):
    """{kind: weight} from five non-negative steps, smallest kind first."""
    w = np.cumsum(np.maximum(np.asarray(steps, float), 0.0))
    return dict(zip(KINDS, (float(v) for v in w)))


def _cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _update(win_mu, win_sig, lose_mu, lose_sig, weight, cfg):
    w2 = win_sig ** 2 + cfg.tau ** 2
    l2 = lose_sig ** 2 + cfg.tau ** 2
    c2 = 2 * cfg.beta ** 2 + w2 + l2
    c = math.sqrt(c2)
    t = (win_mu - lose_mu) / c
    v = _pdf(t) / max(_cdf(t), 1e-12)
    W = v * (v + t)
    shrink_w = min(weight * (w2 / c2) * W, 0.99)
    shrink_l = min(weight * (l2 / c2) * W, 0.99)
    return (win_mu + weight * (w2 / c) * v,
            max(math.sqrt(max(w2 * (1 - shrink_w), 1e-6)), cfg.min_sigma),
            lose_mu - weight * (l2 / c) * v,
            max(math.sqrt(max(l2 * (1 - shrink_l), 1e-6)), cfg.min_sigma))


def replay(df, weights=None, cfg=ratings.DEFAULT):
    """Pre-fight mu and sigma per row (df sorted by date, with r_name,
    b_name, winner, method, finish_round). weights None: every weight 1."""
    state = {}
    n = len(df)
    out = np.empty((n, 4))
    reds, blues, winners = df["r_name"].to_numpy(), df["b_name"].to_numpy(), df["winner"].to_numpy()
    kinds = [kind_of(m, r) for m, r in zip(df["method"], df["finish_round"])]
    for i in range(n):
        red, blue, winner = reds[i], blues[i], winners[i]
        r_mu, r_sig = state.get(red, (cfg.mu0, cfg.sigma0))
        b_mu, b_sig = state.get(blue, (cfg.mu0, cfg.sigma0))
        out[i] = (r_mu, r_sig, b_mu, b_sig)
        if not ratings._is_decisive(winner, red, blue):
            continue
        w = 1.0 if weights is None else weights[kinds[i]]
        if winner == red:
            nr_mu, nr_sig, nb_mu, nb_sig = _update(r_mu, r_sig, b_mu, b_sig, w, cfg)
        else:
            nb_mu, nb_sig, nr_mu, nr_sig = _update(b_mu, b_sig, r_mu, r_sig, w, cfg)
        state[red] = (nr_mu, nr_sig)
        state[blue] = (nb_mu, nb_sig)
    return pd.DataFrame(out, columns=["r_mu_pre", "r_sigma_pre", "b_mu_pre", "b_sigma_pre"], index=df.index)


def win_chance(pre, cfg=ratings.DEFAULT):
    """The rating's own P(red wins) from pre-fight mu and sigma."""
    c = np.sqrt(2 * cfg.beta ** 2 + pre["r_sigma_pre"] ** 2 + pre["b_sigma_pre"] ** 2)
    z = (pre["r_mu_pre"] - pre["b_mu_pre"]) / c
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def rating_log_loss(df, pre, years, cfg=ratings.DEFAULT):
    """Log loss of win_chance on decisive bouts dated in `years` (a pair,
    inclusive)."""
    year = pd.to_datetime(df["date"]).dt.year.to_numpy()
    decisive = np.array([ratings._is_decisive(w, r, b) for w, r, b in zip(df["winner"], df["r_name"], df["b_name"])])
    keep = decisive & (year >= years[0]) & (year <= years[1])
    p = np.clip(win_chance(pre[keep], cfg), 1e-6, 1 - 1e-6)
    y = (df["winner"].to_numpy()[keep] == df["r_name"].to_numpy()[keep]).astype(float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


START = (0.2, 0.1, 0.1, 0.1, 0.1)


def fit_steps(df, years=(2011, 2017), start=START, cfg=ratings.DEFAULT):
    """The five steps minimising the rating's log loss on `years`, replaying
    only bouts dated before the end of `years` (so nothing later is read).
    Powell, each step bounded to [0, 3], from START, at most 600 replays.
    Returns (steps, loss at them, loss at every weight 1, replays)."""
    from scipy.optimize import minimize
    last = pd.to_datetime(df["date"]).dt.year <= years[1]
    part = df[last.to_numpy()]

    def loss(steps):
        return rating_log_loss(part, replay(part, weights_from_steps(steps), cfg), years, cfg)

    res = minimize(loss, np.asarray(start, float), method="Powell", bounds=[(0.0, 3.0)] * 5,
                   options={"xtol": 1e-3, "ftol": 1e-7, "maxfev": 600})
    return np.asarray(res.x, float), float(res.fun), float(rating_log_loss(part, replay(part), years, cfg)), int(res.nfev)


def with_ratings(raw, pre, cfg=ratings.DEFAULT):
    """raw with its six rating columns replaced by `pre`'s."""
    out = raw.copy()
    for c in ("r_mu_pre", "r_sigma_pre", "b_mu_pre", "b_sigma_pre"):
        out[c] = pre[c].to_numpy()
    out["r_mmr_pre"] = ratings.conservative_rating(out["r_mu_pre"], out["r_sigma_pre"])
    out["b_mmr_pre"] = ratings.conservative_rating(out["b_mu_pre"], out["b_sigma_pre"])
    return out
