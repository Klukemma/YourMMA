"""Grade ledger predictions against what the market did afterwards.

Entry rule (no look-ahead): the entry price is the close of the first trading
day whose date (US Eastern) is *after* the day the prediction was made. A
prediction written at 10:00 on Monday enters at Tuesday's close - it never
gets Monday's close, which may already have been moving on the same news.

Exit: the close `horizon_days` trading days after entry.

Scores per prediction:
  abnormal     stock return - benchmark return over the holding window
  signed       direction * abnormal (positive = the call was right)
  hit          signed > 0
  brier        (confidence - hit)^2; 0.25 is what always saying 0.5 earns
  long_net     for +1 calls only: stock return - two spreads, the realistic
               xStocks trade (they cannot be shorted, so -1 calls are "avoid")

The gate (`gate()`) is about money, not accuracy:
  * Only +1 calls can be traded (xStocks cannot be shorted); -1 calls count
    for hit rate and Brier, never toward the edge.
  * A +1 call earns  abnormal - 2*spread : switching out of SPY into the stock
    and back costs two spreads, and holding SPY costs nothing extra.
  * Calls made on the same story are one bet: t-stats are computed over
    clusters (the prediction's `cluster` field, else the ISO week of entry,
    or the month for 21+ day horizons).
  * Free baseline: the 21-day momentum rule's own +1 windows, net of the
    same cost, on exactly the graded windows.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from . import config

NY = ZoneInfo("America/New_York")


def entry_index(trading_days: pd.DatetimeIndex, created_at: str) -> int | None:
    t = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    made_on = pd.Timestamp(t.astimezone(NY).date())
    pos = int(trading_days.searchsorted(made_on, side="right"))
    return pos if pos < len(trading_days) else None


def cluster_key(pred: dict, entry_date) -> str:
    if pred.get("cluster"):
        return str(pred["cluster"])
    d = pd.Timestamp(entry_date)
    if pred.get("horizon_days", 0) >= 21:
        return f"{d.year}-M{d.month:02d}"
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def grade_one(pred: dict, prices: pd.DataFrame, spread: float = config.SPREAD_PER_SIDE) -> dict | None:
    """`prices`: adjusted closes, one column per ticker incl. the benchmark,
    indexed by trading date. None while the window has not closed yet."""
    tk, bm = pred["ticker"], pred.get("benchmark", config.BENCHMARK)
    if tk not in prices or bm not in prices:
        return None
    px = prices[[tk, bm]].dropna()
    i = entry_index(px.index, pred["created_at"])
    if i is None or i + pred["horizon_days"] >= len(px):
        return None
    j = i + pred["horizon_days"]
    r_stock = px[tk].iloc[j] / px[tk].iloc[i] - 1
    r_bm = px[bm].iloc[j] / px[bm].iloc[i] - 1
    abnormal = r_stock - r_bm
    signed = pred["direction"] * abnormal
    hit = signed > 0
    # momentum baseline: sign of abnormal over the 21 days before entry
    mom = None
    if i >= 21:
        prior = (px[tk].iloc[i] / px[tk].iloc[i - 21]) - (px[bm].iloc[i] / px[bm].iloc[i - 21])
        mom = 1 if prior > 0 else -1
    return {
        "id": pred["id"],
        "ticker": tk,
        "direction": pred["direction"],
        "horizon_days": pred["horizon_days"],
        "confidence": pred["confidence"],
        "entry_date": px.index[i].date().isoformat(),
        "exit_date": px.index[j].date().isoformat(),
        "r_stock": r_stock,
        "r_benchmark": r_bm,
        "abnormal": abnormal,
        "signed": signed,
        "hit": bool(hit),
        "brier": (pred["confidence"] - float(hit)) ** 2,
        "long_net": (r_stock - 2 * spread) if pred["direction"] == 1 else None,
        "long_net_abn": (abnormal - 2 * spread) if pred["direction"] == 1 else None,
        "mom_dir": mom,
        "mom_long_net_abn": (abnormal - 2 * spread) if mom == 1 else None,
        "cluster": cluster_key(pred, px.index[i]),
    }


def grade(preds: list[dict], prices: pd.DataFrame, spread: float = config.SPREAD_PER_SIDE):
    graded, pending = [], []
    for p in preds:
        g = grade_one(p, prices, spread)
        (graded if g else pending).append(g or p)
    return pd.DataFrame(graded), pending


def t_clustered(x: pd.Series, clusters: pd.Series) -> float:
    """t-stat of the mean over cluster means: N is the number of distinct
    stories, not the number of rows."""
    m = pd.Series(x.values, index=clusters.values).dropna().groupby(level=0).mean()
    if len(m) < 2 or m.std(ddof=1) == 0:
        return float("nan")
    return float(m.mean() / (m.std(ddof=1) / math.sqrt(len(m))))


def summarize(g: pd.DataFrame) -> dict:
    if g.empty:
        return {"n": 0}
    longs = g[g["direction"] == 1]
    out = {
        "n": int(len(g)),
        "n_long": int(len(longs)),
        "n_avoid": int((g["direction"] == -1).sum()),
        "clusters_long": int(longs["cluster"].nunique()),
        "hit_rate": float(g["hit"].mean()),
        "brier": float(g["brier"].mean()),
        "brier_coinflip": 0.25,
        "long_net_abn_mean": float(longs["long_net_abn"].mean()) if len(longs) else None,
        "long_net_abn_t_clustered": t_clustered(longs["long_net_abn"], longs["cluster"]) if len(longs) else None,
        "long_net_mean": float(longs["long_net"].mean()) if len(longs) else None,
        "momentum_long_net_abn": float(g["mom_long_net_abn"].dropna().mean()) if g["mom_long_net_abn"].notna().any() else None,
        "horizons_used": sorted(int(h) for h in g["horizon_days"].unique()),
    }
    buckets = pd.cut(g["confidence"], [0.5, 0.6, 0.7, 0.8, 1.0], include_lowest=True)
    out["calibration"] = [
        {"confidence": str(b), "n": int(len(s)), "said": float(s["confidence"].mean()), "hit": float(s["hit"].mean())}
        for b, s in g.groupby(buckets, observed=True)
    ]
    out["by_horizon"] = {
        int(h): {"n": int(len(s)), "hit_rate": float(s["hit"].mean()), "mean_signed": float(s["signed"].mean())}
        for h, s in g.groupby("horizon_days")
    }
    out["gate"] = gate(out)
    return out


GATE = {"min_long": 150, "min_clusters": 30, "t": 2.0, "t_multi_horizon": 2.5}


def gate(s: dict) -> dict:
    """PASS only if trading the +1 calls beat holding SPY after costs, beat the
    free momentum rule, on enough independent stories."""
    reasons = []
    if s.get("n_long", 0) < GATE["min_long"]:
        reasons.append(f"only {s.get('n_long', 0)} long calls (need {GATE['min_long']})")
    if s.get("clusters_long", 0) < GATE["min_clusters"]:
        reasons.append(f"only {s.get('clusters_long', 0)} independent stories (need {GATE['min_clusters']})")
    m, t = s.get("long_net_abn_mean"), s.get("long_net_abn_t_clustered")
    need_t = GATE["t_multi_horizon"] if len(s.get("horizons_used", [])) > 1 else GATE["t"]
    if m is None or not m > 0:
        reasons.append("long calls do not beat holding SPY after costs")
    if t is None or not (t >= need_t):
        reasons.append(f"clustered t {t if t is None else round(t, 2)} below {need_t}")
    mom = s.get("momentum_long_net_abn")
    if m is not None and mom is not None and not m > mom:
        reasons.append("does not beat the momentum baseline")
    return {"pass": not reasons, "reasons": reasons}


def load_prices(tickers: set[str]) -> pd.DataFrame:
    from .sources import prices as src
    cols = {}
    for t in sorted(tickers | {config.BENCHMARK}):
        try:
            cols[t] = src.adj_close(t)
        except FileNotFoundError:
            pass
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()
