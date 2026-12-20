"""Study A: do xStocks keep moving after a Polymarket odds jump?
Implements studies/spec_a.py exactly; read that first.

Pipeline:
  collect_markets()   gamma events under the spec's tags -> classified markets
  fetch_histories()   their price series (data-api v2), resumable
  daily_index()       per signal day: one index per family
  observations()      trigger, direction, executable entry/exit, net return
  run()               verdict + baselines -> report dict
"""
from __future__ import annotations

import bisect
import math
import re
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .. import config
from ..sources import kraken
from ..sources import polymarket as pm
from .calibration import cluster_bootstrap
from .spec_a import SPEC_A

STUDY_DIR = config.POLY_DIR / "study_a"
CLUSTER_ORIGIN = pd.Timestamp("2025-08-11")      # a Monday


# ---------- markets ----------

def classify(question: str | None, spec: dict = SPEC_A) -> tuple[str, int] | None:
    q = (question or "").lower()
    for fam, f in spec["families"].items():
        if re.search(f["require"], q) and not re.search(f["exclude"], q):
            for pat, sign in f["rules"]:
                if re.search(pat, q):
                    return fam, sign
    return None


def collect_markets(spec: dict = SPEC_A, deadline: float | None = None) -> list[dict]:
    deadline = deadline or time.monotonic() + 3 * 3600
    seen, out = set(), []
    for closed in ("true", "false"):
        for tag in spec["tags"]:
            for e in pm.iter_events({"closed": closed, "tag_slug": tag,
                                     "end_date_min": spec["window"][0] + "T00:00:00Z"}, deadline):
                if str(e.get("id")) in seen:
                    continue
                seen.add(str(e.get("id")))
                for m in pm.parse_event(e):
                    c = classify(m["question"])
                    if c and m["token"]:
                        out.append({**m, "family": c[0], "sign": c[1]})
    pm._write_gz(STUDY_DIR / "markets.jsonl.gz", out, mode="wt")
    return out


def load_markets() -> list[dict]:
    return list(pm.read_gz(STUDY_DIR / "markets.jsonl.gz"))


def fetch_histories(markets: list[dict], deadline: float | None = None) -> dict:
    deadline = deadline or time.monotonic() + 3 * 3600
    path = STUDY_DIR / "history.jsonl.gz"
    done = {r["token"] for r in pm.read_gz(path)}
    # closed markets never change; open ones are fetched again (later rows win on load)
    todo = [m["token"] for m in markets if m["token"] not in done or not m.get("closed")]
    buf, failed = [], 0
    for tok in todo:
        if time.monotonic() >= deadline:
            break
        try:
            buf.append({"token": tok, "points": pm.fetch_history(tok)})
        except pm.FetchError:
            failed += 1
        if len(buf) >= 100:
            pm._write_gz(path, buf)
            buf = []
    if buf:
        pm._write_gz(path, buf)
    have = {r["token"] for r in pm.read_gz(path)}
    return {"markets": len(markets), "with_history": len(have & {m["token"] for m in markets}), "failed": failed}


def load_histories() -> dict[str, list]:
    return {r["token"]: r["points"] for r in pm.read_gz(STUDY_DIR / "history.jsonl.gz")}


# ---------- signal ----------

class Series:
    """Snapshot lookups on one token's points, by bisection."""

    def __init__(self, points: list):
        self.t = [p[0] for p in points]
        self.p = [p[1] for p in points]

    def at(self, ts: float, stale_h: float) -> float | None:
        i = bisect.bisect_right(self.t, ts) - 1
        if i < 0 or ts - self.t[i] > stale_h * 3600:
            return None
        return self.p[i]


def windows(days: list[pd.Timestamp]) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, float]]:
    """(d, window start, window end, scale) per signal day; UTC-naive timestamps."""
    out = []
    for d in days:
        if d.dayofweek == 0:
            out.append((d, d - pd.Timedelta(days=2), d + pd.Timedelta(days=1), SPEC_A["weekend_scale"]))
        else:
            out.append((d, d, d + pd.Timedelta(days=1), 1.0))
    return out


def _ts(x: pd.Timestamp) -> float:
    return x.replace(tzinfo=timezone.utc).timestamp()


def _end_ts(m: dict) -> float | None:
    t = pm.parse_time(m.get("end"))
    return t.timestamp() if t else None


def daily_index(markets: list[dict], histories: dict, days: list[pd.Timestamp],
                spec: dict = SPEC_A) -> pd.DataFrame:
    """Rows: signal day. Columns: one index per family, plus how many events fed it."""
    lo, hi = spec["price_band"]
    stale = spec["stale_hours"]
    by_event: dict[tuple, list] = {}
    for m in markets:
        pts = histories.get(m["token"])
        if pts:
            by_event.setdefault((m["family"], m["event_id"]), []).append(
                (m, Series(pts), _end_ts(m)))
    rows = []
    for d, w0, w1, scale in windows(days):
        t0, t1 = _ts(w0), _ts(w1)
        moves: dict[str, list] = {f: [] for f in spec["families"]}
        for (fam, _), legs in by_event.items():
            best = None
            for m, s, end in legs:
                if end is None or end - t1 < spec["min_days_left"] * 86400:
                    continue
                p0, p1 = s.at(t0, stale), s.at(t1, stale)
                if p0 is None or p1 is None or not (lo <= p0 <= hi and lo <= p1 <= hi):
                    continue
                key = (abs(p0 - 0.5), str(m["market_id"]))
                if best is None or key < best[0]:
                    best = (key, m["sign"] * (p1 - p0) * scale)
            if best:
                moves[fam].append(best[1])
        row = {"day": d}
        for f, v in moves.items():
            row[f] = float(np.mean(v)) if v else 0.0
            row[f + "_events"] = len(v)
        rows.append(row)
    return pd.DataFrame(rows).set_index("day")


def scores(index: pd.DataFrame, signs: dict, spec: dict = SPEC_A) -> pd.DataFrame:
    """Per asset: score and its z against the previous `z_lookback` days."""
    out = {}
    for a, w in signs.items():
        s = sum(w.get(f, 0) * index[f] for f in spec["families"])
        sd = s.shift(1).rolling(spec["z_lookback"], min_periods=spec["z_min_history"]).std()
        out[(a, "score")] = s
        out[(a, "z")] = s / sd.replace(0, np.nan)
    return pd.DataFrame(out)


# ---------- execution prices ----------

def exec_prices(vwap: pd.DataFrame, dates: list[pd.Timestamp], spec: dict = SPEC_A) -> dict:
    """date -> VWAP of the first hour in [entry_hour, entry_max_hour) with enough trades."""
    out = {}
    for dt in dates:
        for h in range(spec["entry_hour_utc"], spec["entry_max_hour_utc"]):
            key = pd.Timestamp(dt.year, dt.month, dt.day, h, tz="UTC")
            if key in vwap.index and vwap.at[key, "n"] >= spec["min_trades_in_hour"]:
                out[dt] = float(vwap.at[key, "vwap"])
                break
    return out


def asset_returns(days: list[pd.Timestamp], vwap: pd.DataFrame, horizons, spec: dict = SPEC_A) -> pd.DataFrame:
    """Per signal day: forward return for each horizon (entry the day after d,
    exit the day after the k-th next signal day) and the signal-window return
    (momentum baseline)."""
    one = pd.Timedelta(days=1)
    need = set()
    win = windows(days)
    for i, (d, w0, w1, _) in enumerate(win):
        need |= {w0, w1}
        for k in horizons:
            if i + k < len(days):
                need.add(days[i + k] + one)
    px = exec_prices(vwap, sorted(need), spec)
    rows = []
    for i, (d, w0, w1, _) in enumerate(win):
        r = {"day": d}
        entry = px.get(w1)
        for k in horizons:
            ex = px.get(days[i + k] + one) if i + k < len(days) else None
            r[f"r{k}"] = (ex / entry - 1) if entry and ex else np.nan
        r["r_window"] = (px[w1] / px[w0] - 1) if px.get(w0) and px.get(w1) else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("day")


# ---------- observations and stats ----------

def cluster_of(d: pd.Timestamp) -> int:
    return int((d - CLUSTER_ORIGIN).days // 14)


def observations(sc: pd.DataFrame, rets: dict[str, pd.DataFrame], assets: list[str], z: float,
                 k: int, spec: dict = SPEC_A, lag: int = 0) -> pd.DataFrame:
    """One row per signal day with at least one triggered asset that has a
    return: mean signed net, always-long net, momentum net, flipped net.
    `lag` > 0 uses the score from `lag` signal days earlier (placebo)."""
    c2 = 2 * spec["cost_per_side"]
    rows = []
    days = list(sc.index)
    for i, d in enumerate(days):
        j = i - lag
        if j < 0:
            continue
        sig, lng, mom, flip, used = [], [], [], [], []
        for a in assets:
            zz = sc[(a, "z")].iloc[j]
            if not np.isfinite(zz) or abs(zz) < z:
                continue
            r = rets[a].at[d, f"r{k}"] if d in rets[a].index else np.nan
            if not np.isfinite(r):
                continue
            D = float(np.sign(sc[(a, "score")].iloc[j]))
            rw = rets[a].at[d, "r_window"]
            sig.append(D * r - c2)
            lng.append(r - c2)
            flip.append(-D * r - c2)
            if np.isfinite(rw) and rw != 0:
                mom.append(float(np.sign(rw)) * r - c2)
            used.append(a)
        if sig:
            rows.append({"day": d, "net": float(np.mean(sig)), "long_net": float(np.mean(lng)),
                         "flip_net": float(np.mean(flip)), "mom_net": float(np.mean(mom)) if mom else np.nan,
                         "assets": ",".join(used), "cluster": cluster_of(d)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["excess_vs_long"] = df["net"] - df["long_net"]
    return df


def stats(df: pd.DataFrame, col: str, spec: dict = SPEC_A) -> dict:
    x = df[col].dropna() if not df.empty and col in df else pd.Series(dtype=float)
    if len(x) == 0:
        return {"n": 0}
    cl = df.loc[x.index, "cluster"].to_numpy()
    bs = cluster_bootstrap(x.to_numpy(float), cl, spec["bootstrap"]["B"], spec["bootstrap"]["seed"])
    return {"n": int(len(x)), "clusters": int(len(set(cl))), "mean": float(x.mean()),
            "se_clustered": float(bs.std(ddof=1)) if len(bs) > 1 else None,
            "lower95": float(np.percentile(bs, 5)), "lower90": float(np.percentile(bs, 10)),
            "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]}


def drop_best_cluster_mean(df: pd.DataFrame) -> float | None:
    if df.empty or df["cluster"].nunique() < 2:
        return None
    best = df.groupby("cluster")["net"].sum().idxmax()
    return float(df.loc[df["cluster"] != best, "net"].mean())


def verdict(disc: pd.DataFrame, conf: pd.DataFrame, spec: dict = SPEC_A) -> dict:
    sd, sc = stats(disc, "net"), stats(conf, "net")
    ex = stats(conf, "excess_vs_long")
    drop = drop_best_cluster_mean(conf)
    checks = {
        "discovery mean net > 0": sd.get("n", 0) > 0 and sd["mean"] > 0,
        "confirmation lower95 > 0": sc.get("n", 0) > 0 and sc["lower95"] > 0,
        "confirmation lower90 of excess vs always-long > 0": ex.get("n", 0) > 0 and ex["lower90"] > 0,
        "confirmation mean > 0 without best cluster": drop is not None and drop > 0,
    }
    enough = sc.get("n", 0) >= spec["min_confirmation_days"] and sc.get("clusters", 0) >= spec["min_confirmation_clusters"]
    v = "PASS" if all(checks.values()) and enough else ("INCONCLUSIVE" if not enough else "FAIL")
    return {"verdict": v, "checks": checks, "enough_data": enough, "discovery": sd, "confirmation": sc,
            "confirmation_excess_vs_long": ex, "confirmation_drop_best_cluster_mean": drop}


def forward_verdict(fw: pd.DataFrame, spec: dict = SPEC_A) -> dict:
    s, ex = stats(fw, "net"), stats(fw, "excess_vs_long")
    drop = drop_best_cluster_mean(fw)
    checks = {"forward lower95 > 0": s.get("n", 0) > 0 and s["lower95"] > 0,
              "forward lower90 of excess vs always-long > 0": ex.get("n", 0) > 0 and ex["lower90"] > 0,
              "forward mean > 0 without best cluster": drop is not None and drop > 0}
    enough = s.get("n", 0) >= spec["min_confirmation_days"] and s.get("clusters", 0) >= spec["min_confirmation_clusters"]
    v = "PASS" if all(checks.values()) and enough else ("INCONCLUSIVE" if not enough else "FAIL")
    return {"verdict": v, "from": spec["forward_from"], "checks": checks, "enough_data": enough,
            "stats": s, "excess_vs_long": ex, "drop_best_cluster_mean": drop}


def learned_signs(index: pd.DataFrame, rets: dict, assets: list[str], split: pd.Timestamp,
                  spec: dict = SPEC_A) -> dict:
    """Sign of the discovery-period correlation between each family index and
    the asset's own signal-window return (fixed sign if undefined)."""
    out = {}
    for a in assets:
        out[a] = {}
        r = rets[a]["r_window"]
        for f in spec["families"]:
            x = pd.concat([index[f], r], axis=1).loc[:split].dropna()
            x = x[x[f] != 0]
            c = x.corr().iloc[0, 1] if len(x) > 5 else np.nan
            out[a][f] = int(np.sign(c)) if np.isfinite(c) and c != 0 else spec["asset_signs"][a].get(f, 0)
    return out


def run(spec: dict = SPEC_A) -> dict:
    markets = load_markets()
    hist = load_histories()
    spy = kraken.daily("SPY")                   # calendar: weekdays with a SPYx candle
    days = [pd.Timestamp(d) for d in sorted(spy["date"])      # through today: the forward holdout
            if spec["window"][0] <= d and pd.Timestamp(d).dayofweek < 5]
    index = daily_index(markets, hist, days, spec)
    assets = spec["primary_assets"] + spec["exploratory_assets"]
    horizons = [spec["horizon_days"]] + spec["exploratory_horizons"]
    rets = {a: asset_returns(days, kraken.hourly_vwap(kraken.load_trades(a)), horizons, spec) for a in assets}
    split = pd.Timestamp(spec["split_date"])
    sc = scores(index, {a: spec["asset_signs"][a] for a in assets}, spec)

    end = pd.Timestamp(spec["window"][1])
    fwd_from = pd.Timestamp(spec["forward_from"])

    def halves(df):
        if df.empty:
            return df, df
        return df[df["day"] <= split], df[(df["day"] > split) & (df["day"] <= end)]

    def forward(df):
        return df[df["day"] >= fwd_from] if not df.empty else df

    prim = spec["primary_assets"]
    obs = observations(sc, rets, prim, spec["z_threshold"], spec["horizon_days"], spec)
    disc, conf = halves(obs)
    out = {"spec_version": spec["version"], "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "data": {"markets": len(markets), "with_history": sum(1 for m in markets if hist.get(m["token"])),
                    "by_family": {f: sum(1 for m in markets if m["family"] == f) for f in spec["families"]},
                    "signal_days": len(days), "first_day": str(days[0].date()) if days else None,
                    "last_day": str(days[-1].date()) if days else None,
                    "days_with_events": {f: int((index[f + "_events"] > 0).sum()) for f in spec["families"]},
                    "trades": {a: int(len(kraken.load_trades(a))) for a in assets}},
           "primary": verdict(disc, conf, spec),
           "forward": forward_verdict(forward(obs), spec)}
    for name, col in (("always_long", "long_net"), ("momentum", "mom_net"), ("flipped", "flip_net")):
        out.setdefault("baselines", {})[name] = {"discovery": stats(disc, col), "confirmation": stats(conf, col)}
    pl = observations(sc, rets, prim, spec["z_threshold"], spec["horizon_days"], spec, lag=2)
    pd_, pc = halves(pl)
    out["baselines"]["placebo_lag2"] = {"discovery": stats(pd_, "net"), "confirmation": stats(pc, "net")}
    ls = learned_signs(index, rets, prim, split, spec)
    sc_l = scores(index, ls, spec)
    ld, lc = halves(observations(sc_l, rets, prim, spec["z_threshold"], spec["horizon_days"], spec))
    out["baselines"]["learned_signs"] = {"signs": ls, "confirmation": stats(lc, "net")}
    expl = {}
    for z in spec["exploratory_z"]:
        d_, c_ = halves(observations(sc, rets, prim, z, spec["horizon_days"], spec))
        expl[f"z={z}"] = {"discovery": stats(d_, "net"), "confirmation": stats(c_, "net")}
    for k in spec["exploratory_horizons"]:
        d_, c_ = halves(observations(sc, rets, prim, spec["z_threshold"], k, spec))
        expl[f"horizon={k}d"] = {"discovery": stats(d_, "net"), "confirmation": stats(c_, "net")}
    for a in assets:
        d_, c_ = halves(observations(sc, rets, [a], spec["z_threshold"], spec["horizon_days"], spec))
        expl[f"asset={a}"] = {"discovery": stats(d_, "net"), "confirmation": stats(c_, "net")}
    out["exploratory"] = expl
    # Does the map point the right way at all? Same-window agreement on triggered days.
    agree = []
    for a in prim:
        z = sc[(a, "z")]
        rw = rets[a]["r_window"].reindex(sc.index)
        m = (z.abs() >= spec["z_threshold"]) & rw.notna() & (rw != 0)
        agree += list(np.sign(sc[(a, "score")][m]) == np.sign(rw[m]))
    out["same_window_agreement"] = {"n": len(agree), "share": float(np.mean(agree)) if agree else None}
    out["_obs"] = obs
    return out
