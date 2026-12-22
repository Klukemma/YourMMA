"""G1-16: our picks' record beside the market's own, on the same games.

One scorer for the NFL and soccer apps (the UFC app has its own). A row is
one graded game:

    ours       {outcome: our chance}, e.g. {"home": .62, "away": .38} or
               {"H": .5, "D": .27, "A": .23}, in the order a tie is broken
    ours_pick  the pick that was logged (what "right" grades)
    market     {outcome: the market's chance, the bookmaker's cut removed},
               or None where no price was logged before kickoff
    outcome    what happened (a key of `ours`)
    group      its week or matchday: the paired interval is grouped on it,
               as games of one week share news, weather and the market's mood

Our whole record counts every row. The market is scored only on the rows
with a logged price, and ours again on exactly those rows - so the two lines
beside each other are the same games, and how many is said with them.

The paired difference is our log loss minus the market's, game by game,
with a LEVEL interval from the week-grouped (cluster-robust) standard error.
Below zero means our chances were closer than the market's. A record of
fewer than SMALL_GROUPS groups or SMALL_GAMES games is flagged as small: its
interval is rough and its sign is not a finding.
"""
import math
from statistics import NormalDist

LEVEL = 0.95
SMALL_GROUPS = 10
SMALL_GAMES = 100
_EPS = 1e-12


def _loss(chances, outcome):
    return -math.log(min(max(float(chances[outcome]), _EPS), 1 - _EPS))


def likeliest(chances):
    """The outcome with the highest chance; a tie goes to the first listed."""
    return max(chances, key=lambda k: chances[k])


def _side(rows, picks):
    right = sum(p == r["outcome"] for r, p in zip(rows, picks))
    return {"games": len(rows), "right": right, "rate": right / len(rows) if rows else None}


def score(rows):
    """{"all": our record on every row, "priced": rows with a market price,
    "ours"/"market": each side on those rows (games, right, rate, log_loss),
    "diff": {mean, lo, hi, level, groups} (ours minus the market's log loss)
    or None, "small": True when the priced rows are a small sample}."""
    rows = list(rows)
    out = {"all": _side(rows, [r["ours_pick"] for r in rows]), "priced": 0, "ours": None, "market": None,
           "diff": None, "small": None, "level": LEVEL}
    priced = [r for r in rows if r.get("market")]
    out["priced"] = len(priced)
    if not priced:
        return out
    ours = [_loss(r["ours"], r["outcome"]) for r in priced]
    market = [_loss(r["market"], r["outcome"]) for r in priced]
    out["ours"] = dict(_side(priced, [r["ours_pick"] for r in priced]), log_loss=sum(ours) / len(ours))
    out["market"] = dict(_side(priced, [likeliest(r["market"]) for r in priced]),
                         log_loss=sum(market) / len(market))
    d = [a - b for a, b in zip(ours, market)]
    n, mean = len(d), sum(d) / len(d)
    groups = {}
    for r, x in zip(priced, d):
        groups.setdefault(r["group"], []).append(x)
    g = len(groups)
    lo = hi = None
    if g >= 2:
        var = g / (g - 1) * sum((sum(v) - len(v) * mean) ** 2 for v in groups.values()) / n ** 2
        z = NormalDist().inv_cdf(0.5 + LEVEL / 2)
        lo, hi = mean - z * math.sqrt(var), mean + z * math.sqrt(var)
    out["diff"] = {"mean": mean, "lo": lo, "hi": hi, "level": LEVEL, "groups": g}
    out["small"] = g < SMALL_GROUPS or n < SMALL_GAMES
    return out
