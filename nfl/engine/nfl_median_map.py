"""True medians for the receiving-yards projection: a walk-forward monotone
map (B1-11). Shipped by experiments/median_map_test.py (pre-registered, run
once on 2026-12-23: each team's top three receivers went over 50.3% of the
time in 2016-2019 and in 2020-2025, against 51.8% and 51.9% unmapped, with
the average miss 0.057 yards lower and no projection group further from
50%). Rushing and passing failed, so only receiving is mapped (MAPPED).

The map for season S is fitted on the shipped model's walk-forward
projections and outcomes of the rows receiving is measured on, seasons
2014 to S - 1: the projections cut at their 5%, ..., 95% quantiles into 20
bins, each bin's median projection and median outcome, an increasing
isotonic fit of the medians weighted by the bin's rows; the mapped
projection interpolates between those points, beyond the end points moves
the projection by the end point's gap, and is never below 0. It keeps the
order of any two players. The first mapped season is 2016.

A check on the games from 2026-12-23 through the 2027 season (the test's
future guard) can still take the map back.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

MAPPED = ("rec",)
BINS = 20
FROM = 2014          # the first season of out-of-sample projections a map reads
FIRST = 2016         # the first mapped season


class MedianMap:
    """The monotone map from a projection to the median outcome."""

    def fit(self, proj, actual, bins=BINS):
        proj, actual = np.asarray(proj, float), np.asarray(actual, float)
        edges = np.quantile(proj, np.linspace(0, 1, bins + 1)[1:-1])
        k = np.searchsorted(edges, proj, side="right")
        xs, ys, ws = [], [], []
        for b in range(bins):
            m = k == b
            if m.any():
                xs.append(float(np.median(proj[m])))
                ys.append(float(np.median(actual[m])))
                ws.append(float(m.sum()))
        d = pd.DataFrame({"x": xs, "y": ys, "w": ws})
        d["yw"] = d["y"] * d["w"]
        d = d.groupby("x", sort=True)[["yw", "w"]].sum()
        x = d.index.to_numpy(float)
        y = (d["yw"] / d["w"]).to_numpy(float)
        self.x = x
        self.y = IsotonicRegression(increasing=True).fit(x, y, sample_weight=d["w"].to_numpy(float)).predict(x)
        return self

    def predict(self, proj):
        p = np.asarray(proj, float)
        out = np.interp(p, self.x, self.y)
        lo, hi = p < self.x[0], p > self.x[-1]
        out[lo] = p[lo] + (self.y[0] - self.x[0])
        out[hi] = p[hi] + (self.y[-1] - self.x[-1])
        return np.where(np.isfinite(p), np.maximum(out, 0.0), np.nan)

    def points(self):
        return [[round(float(a), 3), round(float(b), 3)] for a, b in zip(self.x, self.y)]


def _rows(frame, stat, proj):
    import nfl_props as npr
    return (npr.labelled(frame) & npr.measured(frame, stat) & proj.notna()).to_numpy()


def fit_for(frame, proj, stat, season):
    """The map season `season` reads: from `proj` (the walk-forward
    projections of `frame`'s rows) and outcomes of seasons FROM to
    season - 1; None with no such rows."""
    import nfl_props as npr
    s = frame["season"].to_numpy()
    train = _rows(frame, stat, proj) & (s >= FROM) & (s <= season - 1)
    if not train.any():
        return None
    return MedianMap().fit(proj.to_numpy(float)[train], frame[npr.YARDS[stat]].to_numpy(float)[train])


def walk(frame, proj, stat, first=FIRST):
    """The walk-forward mapped projections: season S's rows through the map
    fitted on seasons FROM to S - 1 (NaN before `first`)."""
    out = pd.Series(np.nan, index=frame.index)
    b = proj.to_numpy(float)
    s = frame["season"].to_numpy()
    for season in sorted(set(s[np.isfinite(b)])):
        if season < first:
            continue
        m = fit_for(frame, proj, stat, season)
        test = (s == season) & np.isfinite(b)
        if m is not None:
            out[test] = m.predict(b[test])
    return out
