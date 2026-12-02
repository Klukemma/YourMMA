"""Study C: are Polymarket favorites underpriced once spread and carry are paid?

Implements the pre-registered SPEC (studies/spec.py). One observation per
event per lead bucket:

  * As-of dates are Mondays 00:00 UTC; lead = endDate - t (known at t).
  * Valid t: market started, t <= endDate - 3 days, t <= closedTime - 1 day,
    and before a sports market's game start.
  * The FIRST valid Monday in the bucket whose favorite is in the band is the
    entry; the position is held to resolution even if the favorite changes.
  * Single market: favorite side = max(p, 1-p) of the token-0 price.
    negRisk event: only YES legs; the top leg, if in band (at most one can be).
    Monday skipped when the legs' sum is outside the allowed band.
    Other multi-market events (ladders): every in-band leg's favorite, averaged
    into one observation.
  * Net per share at half-spread h:  payoff - q - h - carry,
    carry = (q + h) * DTB3(t) * hold_days / 365, hold_days = closedTime - t.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ..sources.polymarket import parse_time, price_at, resolve
from .spec import SPEC


def mondays(start: datetime, stop: datetime):
    t = (start + timedelta(days=(7 - start.weekday()) % 7)).replace(hour=0, minute=0, second=0, microsecond=0)
    if t < start:
        t += timedelta(days=7)
    while t <= stop:
        yield t
        t += timedelta(days=7)


def _rate_at(dtb3: pd.Series | None, t: datetime) -> float:
    if dtb3 is None or dtb3.empty:
        return 0.0
    s = dtb3.loc[:pd.Timestamp(t.date())]
    return float(s.iloc[-1]) / 100.0 if len(s) else 0.0


def _payoff(outcome: str, side_yes: bool) -> float:
    if outcome == "split":
        return 0.5
    won = (outcome == "yes") == side_yes
    return 1.0 if won else 0.0


def _valid_window(m: dict, spec: dict):
    start, end, closed = parse_time(m["start"]), parse_time(m["end"]), parse_time(m["closed_time"])
    if not (start and end and closed):
        return None
    # never at or after the deadline's last 3 days, never once settlement is a day away
    stop = min(end - timedelta(days=3), closed - timedelta(days=1))
    game = parse_time(m.get("game_start"))
    if game:
        stop = min(stop, game - timedelta(seconds=1))
    return start, end, closed, stop


def _row(event_id, kind, bucket, t, legs, spec, dtb3):
    """legs: list of (q, side_yes, outcome, flags, closed, end, extra)."""
    r = _rate_at(dtb3, t)
    nets = {h: [] for h in spec["half_spreads"]}
    qs, holds, carries0, pays = [], [], [], []
    flags = {"disputed": False, "extended": False}
    for q, side_yes, outcome, fl, closed, end, _ in legs:
        hold = max((closed - t).total_seconds() / 86400, 0.0)
        pay = _payoff(outcome, side_yes)
        for h in spec["half_spreads"]:
            carry = (q + h) * r * hold / 365
            nets[h].append(pay - q - h - carry)
        qs.append(q), holds.append(hold), carries0.append(q * r * hold / 365), pays.append(pay)
        flags["disputed"] |= fl["disputed"]
        flags["extended"] |= fl["extended"]
    closed_last = max(x[4] for x in legs)
    end_first = min(x[5] for x in legs)
    out = {
        "event_id": event_id, "kind": kind, "bucket": bucket,
        "asof": t.date().isoformat(), "end": end_first.date().isoformat(),
        "resolved": closed_last.date().isoformat(),
        "cluster": f"{closed_last.isocalendar()[0]}-W{closed_last.isocalendar()[1]:02d}",
        "q": float(np.mean(qs)), "side_yes": legs[0][1] if len(legs) == 1 else None,
        "payoff": float(np.mean(pays)), "won": float(np.mean(pays)),
        "hold_days": float(np.mean(holds)), "rate": r, "carry0": float(np.mean(carries0)),
        "n_legs_used": len(legs), **flags,
    }
    for h in spec["half_spreads"]:
        out[f"net_{h:g}"] = float(np.mean(nets[h]))
    return out


def observations(markets: list[dict], histories: dict, dtb3: pd.Series | None = None,
                 spec: dict = SPEC) -> tuple[pd.DataFrame, dict]:
    """(rows, exclusion counts)."""
    excl: dict[str, int] = {}

    def skip(reason, n=1):
        excl[reason] = excl.get(reason, 0) + n

    lo, hi = spec["favorite_band"]
    stale = spec["stale_hours"]
    by_event: dict[str, list[dict]] = {}
    for m in markets:
        by_event.setdefault(m["event_id"], []).append(m)

    rows = []
    for eid, ms in by_event.items():
        legs = []
        for m in ms:
            pts = histories.get(m.get("token"))
            if pts is None:
                continue                     # not a candidate / not fetched
            outcome, flags = resolve(m)
            win = _valid_window(m, spec)
            legs.append({"m": m, "pts": pts, "outcome": outcome, "flags": flags, "win": win})
        if not legs:
            continue
        if any(l["outcome"] == "unresolved" for l in legs):
            skip("unresolved leg")
            continue
        if any(l["win"] is None for l in legs):
            skip("missing dates")
            continue
        if not any(l["pts"] for l in legs):
            skip("no price history")
            continue
        neg = ms[0]["neg_risk"] and len(ms) > 1
        kind = "negrisk" if neg else ("ladder" if len(ms) > 1 else "single")
        if neg and len(legs) < len(ms):
            skip("negRisk legs missing history")
            continue
        start = min(l["win"][0] for l in legs)
        stop = max(l["win"][3] for l in legs)
        for bucket, (blo, bhi) in list(spec["lead_buckets"].items()) + [("primary", spec["primary_lead"])]:
            entered, bad_sum = None, False
            for t in mondays(start, stop):
                cand = []
                prices = []
                for l in legs:
                    s0, end, closed, lstop = l["win"]
                    lead = (end - t).total_seconds() / 86400
                    p = price_at(l["pts"], t, stale) if s0 <= t <= lstop else None
                    prices.append(p)
                    if p is None or not (blo <= lead <= bhi):
                        continue
                    if neg:
                        if lo <= p <= hi:
                            cand.append((p, True, l["outcome"], l["flags"], closed, end, None))
                    else:
                        q, side_yes = (p, True) if p >= 0.5 else (1 - p, False)
                        if lo <= q <= hi:
                            cand.append((q, side_yes, l["outcome"], l["flags"], closed, end, None))
                if neg:
                    priced = [p for p in prices if p is not None]
                    if len(priced) < len(legs):
                        continue
                    s = sum(priced)
                    if not (spec["negrisk_sum_band"][0] <= s <= spec["negrisk_sum_band"][1]):
                        bad_sum = True
                        continue
                    cand = sorted(cand, key=lambda c: -c[0])[:1]
                if cand:
                    entered = _row(eid, kind, bucket, t, cand, spec, dtb3)
                    break
            if entered:
                rows.append(entered)
            elif bad_sum and bucket == "primary":
                skip("negRisk event: legs never summed to 0.95-1.10 on an in-window Monday")
    df = pd.DataFrame(rows)
    if not df.empty:
        df["period"] = np.where(df["end"] <= spec["split_date"], "discovery", "confirmation")
    return df, excl


def cluster_bootstrap(x: np.ndarray, clusters: np.ndarray, B: int = 10000, seed: int = 0) -> np.ndarray:
    """Means of B resamples drawn by cluster (whole clusters with replacement)."""
    rng = np.random.default_rng(seed)
    labels, inv = np.unique(clusters, return_inverse=True)
    k = len(labels)
    sums = np.bincount(inv, weights=x, minlength=k)
    counts = np.bincount(inv, minlength=k).astype(float)
    draws = rng.integers(0, k, size=(B, k))
    return sums[draws].sum(axis=1) / counts[draws].sum(axis=1)


def _stats(df: pd.DataFrame, col: str, spec: dict) -> dict:
    if df.empty:
        return {"n": 0}
    x = df[col].to_numpy(float)
    bs = cluster_bootstrap(x, df["cluster"].to_numpy(), spec["bootstrap"]["B"], spec["bootstrap"]["seed"])
    rng = np.random.default_rng(1)
    iid = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]) if len(x) > 1 else np.array([x.mean()])
    se = float(bs.std(ddof=1)) if len(bs) > 1 else float("nan")
    return {
        "n": int(len(x)), "clusters": int(df["cluster"].nunique()),
        "mean": float(x.mean()), "se_clustered": se, "se_iid": float(iid.std(ddof=1)) if len(iid) > 1 else float("nan"),
        "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
        "lower95_one_sided": float(np.percentile(bs, 5)),
        "mde": 2.5 * se,
    }


def primary(df: pd.DataFrame, spec: dict = SPEC) -> dict:
    col = f"net_{spec['primary_half_spread']:g}"
    p = df[df["bucket"] == "primary"] if not df.empty else df
    disc = _stats(p[p["period"] == "discovery"] if not p.empty else p, col, spec)
    conf = _stats(p[p["period"] == "confirmation"] if not p.empty else p, col, spec)
    if conf.get("n", 0) < spec["min_confirmation_events"] or conf.get("clusters", 0) < spec["min_confirmation_clusters"]:
        verdict = "INCONCLUSIVE"
    elif disc.get("n", 0) and disc["mean"] > 0 and conf["lower95_one_sided"] > 0:
        verdict = "PASS"
    else:
        verdict = "FAIL"
    return {"metric": col, "verdict": verdict, "discovery": disc, "confirmation": conf}


def exploratory(df: pd.DataFrame, spec: dict = SPEC) -> dict:
    if df.empty:
        return {}
    col = f"net_{spec['primary_half_spread']:g}"
    out = {"by_bucket": {}, "by_side": {}, "by_kind": {}, "robustness": {}, "reliability": []}
    for b, s in df.groupby("bucket"):
        out["by_bucket"][b] = {h: _stats(s, f"net_{h:g}", spec)["mean"] for h in spec["half_spreads"]} | {"n": int(len(s))}
    p = df[df["bucket"] == "primary"]
    single = p[p["kind"] == "single"]
    for name, s in (("yes_favorite", single[single["side_yes"] == True]),       # noqa: E712
                    ("no_favorite", single[single["side_yes"] == False])):     # noqa: E712
        out["by_side"][name] = _stats(s, col, spec)
    for k, s in p.groupby("kind"):
        out["by_kind"][k] = _stats(s, col, spec)
    out["robustness"]["without_extended"] = _stats(p[~p["extended"]], col, spec)
    out["robustness"]["without_disputed"] = _stats(p[~p["disputed"]], col, spec)
    bins = [0.80, 0.85, 0.90, 0.95, 0.97 + 1e-9]
    for (a, b), s in zip(zip(bins[:-1], bins[1:]), [p[(p["q"] >= a) & (p["q"] < b)] for a, b in zip(bins[:-1], bins[1:])]):
        if len(s):
            out["reliability"].append({"price": f"{a:.2f}-{min(b, 0.97):.2f}", "n": int(len(s)),
                                       "mean_price": float(s["q"].mean()), "won": float(s["won"].mean())})
    raw = float((p["payoff"] - p["q"]).mean())           # apparent edge: no spread, no carry
    carry = float(p["carry0"].mean())
    out["apparent_edge_no_costs"] = raw
    out["mean_carry"] = carry
    out["carry_share_of_apparent_edge"] = carry / raw if raw > 0 else None
    out["break_even_half_spread"] = float((p["payoff"] - p["q"] - p["carry0"]).mean())
    return out


def dollars_per_year(df: pd.DataFrame, capital: float = 200.0, positions: int = 10, spec: dict = SPEC,
                     half_spread: float | None = None) -> dict:
    """Expected $/yr and its SD if `capital` were cycled through such bets in
    `positions` equal slices. Assumes independence: optimistic on risk."""
    p = df[df["bucket"] == "primary"] if not df.empty else df
    if p.empty:
        return {}
    h = spec["primary_half_spread"] if half_spread is None else half_spread
    per_dollar = (p[f"net_{h:g}"] / (p["q"] + h)).to_numpy(float)
    hold = max(float(p["hold_days"].mean()), 1.0)
    turns = 365.0 / hold
    mean_yr = capital * per_dollar.mean() * turns
    sd_yr = capital * per_dollar.std(ddof=1) / math.sqrt(positions) * math.sqrt(turns)
    return {"half_spread": h, "capital": capital, "positions": positions, "mean_hold_days": hold, "turns_per_year": turns,
            "expected_per_year": mean_yr, "sd_per_year": sd_yr,
            "prob_losing_year_normal_approx": float(0.5 * (1 + math.erf((0 - mean_yr) / (sd_yr * math.sqrt(2))))) if sd_yr > 0 else None}


def spread_census(open_rows: list[dict], spec: dict = SPEC) -> dict:
    lo, hi = spec["favorite_band"]
    halves = []
    for r in open_rows:
        b, a = r.get("best_bid"), r.get("best_ask")
        if b is None or a is None or a <= b:
            continue
        mid = (a + b) / 2
        q = max(mid, 1 - mid)
        if lo <= q <= hi:
            halves.append((a - b) / 2)
    if not halves:
        return {"n": 0}
    h = np.array(halves)
    return {"n": int(len(h)), "median_half_spread": float(np.median(h)),
            "p75_half_spread": float(np.percentile(h, 75)), "share_at_or_below_1c": float((h <= 0.01).mean())}
