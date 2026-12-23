"""D1-11: the round chart, built from the finish bar so the two agree.

P(distance) is 1 - the finish bar (the card's p_finish); the finish chance
is split across rounds by a small model per scheduled length (3 or 5
rounds): a multinomial logistic regression of the finishing round on the
logit of the distilled finish student's raw prediction, which was taught on
market prices and never saw a result. Fewer than MIN_SPLIT finished bouts
of a length, or a round with none, falls back to the pooled finish-round
shares. This is the chart experiments/round_chart_test.py scored, walk-
forward on 5,427 bouts from 2016, against pooled round shares (it passed);
the test's own copy of these lines is the registered one.
"""
import numpy as np

MIN_SPLIT = 30
LENGTHS = (3, 5)
SOURCE = "the finish bar, split by round"


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def split_model(logit_s, rounds, k):
    """P(round | finish), rounds 0..k-1, as a function of logit(s)."""
    from sklearn.linear_model import LogisticRegression
    rounds = np.asarray(rounds, int)
    counts = np.bincount(rounds, minlength=k).astype(float)
    if len(rounds) < MIN_SPLIT or (counts[:k] == 0).any():
        shares = counts[:k] / counts[:k].sum() if counts[:k].sum() else np.full(k, 1.0 / k)
        return lambda x: np.tile(shares, (len(np.atleast_1d(x)), 1))
    m = LogisticRegression(C=1.0, max_iter=2000)
    m.fit(np.asarray(logit_s, float).reshape(-1, 1), rounds)
    return lambda x: m.predict_proba(np.asarray(x, float).reshape(-1, 1))


def fit_splits(student_raw, finish_round, total_rounds, method):
    """{k: split} from the finished bouts of each scheduled length."""
    s = np.asarray(student_raw, float)
    k_all = np.asarray([int(v) if v == v and v is not None else 0 for v in total_rounds])
    finished = np.asarray([m in ("KO/TKO", "Submission") for m in method])
    out = {}
    for k in LENGTHS:
        rnd = []
        keep = []
        for i, (r, kk, f) in enumerate(zip(finish_round, k_all, finished)):
            try:
                r = int(r)
            except (TypeError, ValueError):
                continue
            if f and kk == k and 1 <= r <= k and np.isfinite(s[i]):
                keep.append(i)
                rnd.append(r - 1)
        out[k] = split_model(_logit(s[keep]), rnd, k)
    return out


def chart(p_finish, student_raw, k, splits):
    """{"by_round": [k chances], "distance", "source"}, or None."""
    if splits is None or k not in splits or p_finish is None or student_raw is None:
        return None
    f = float(p_finish)
    if not 0.0 <= f <= 1.0 or not np.isfinite(float(student_raw)):
        return None
    shares = splits[k](_logit([float(student_raw)]))[0]
    return {"by_round": [float(f * v) for v in shares], "distance": float(1.0 - f), "source": SOURCE}
