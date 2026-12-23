"""C1-18: which way of removing the bookmaker's margin reads the outcomes best?
One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file scored any
method against any outcome.

  The question. Every parlays file reads a leg's market chance by
  PROPORTIONAL removal of the margin (its inverse price's share of the
  book). The page's "by the prices" returns rest on it. Proportional removal
  is known to read longshots generously; ADDITIVE (equal margin), POWER and
  SHIN take more of the margin from the longshot (parlays/engine/devig.py,
  one shared function for all four). This test decides which reading the
  parlays page may show beside today's, as a report-only column. It never
  changes a v1 or v2 ticket, its legs or its records: a rule reaches
  another method only through its own new version (C1-16, C1-17).

  What was seen before. sameday_backtest.json's dog block reports the
  equal-margin (additive) reading of the in-band underdogs beside the
  proportional one (equal_margin, generous_words), and the approved spec
  quotes the realised (+4.5%) against the price-implied (-11%) return.
  No method has been scored against outcomes in this repository.

  The events. One row per priced event, built by --build into
  devig_test_events.csv.gz (hashed at registration), from these files and
  nothing else, every event dated in FIRST (2016-08-01..2023-08-08) or
  LAST3 (2023-08-09..2026-08-08), the registered periods of the parlays
  records (sameday_backtest.DOG_PERIODS):
    ufc_moneyline   parlays/data/legs_ufc.csv.gz: the two corners' prices
                    at the card's snapshot - the pick's own price and the
                    other's from the pick's proportional chance
                    (devig.two_way_from_pick). Decided fights only.
    nfl_moneyline   parlays/data/legs_nfl.csv.gz, the same way: nflverse
                    closing moneylines. A tie is left out.
    nfl_lines       parlays/data/legs_v2_nfl_lines.csv.gz: the closing
                    spread and total, each a two-way event. A push is left
                    out.
    soccer_1x2      every match of parlays/data/legs_v2_soccer.csv.gz (every
                    league in the app), its three prices (home, draw, away)
                    read from soccer/data at the snapshot that row was priced
                    at: the pre-match average (avg_*) for price_source "pre",
                    the closing average (avgc_*) for "close". The draw's
                    price is what the dog files lack; it is read here, the
                    v1 files stay byte for byte as measured.
    soccer_ou25     every match of parlays/data/legs_v2_ou25.csv.gz: over and
                    under 2.5 at the pre-match average, from soccer/data.
    ufc_method      parlays/data/legs_v2_ufc_method.csv.gz: a fight's six
                    props (each corner by KO/TKO, submission, decision) when
                    all six are priced and exactly one landed.
  A row needs every price above 1.0 and a known outcome.

  The measure. Each method gives each event's chances (devig.devig_matrix);
  the event's loss is -ln(the chance of what happened). For a period, a
  method's score is the mean over the six families of each family's mean
  loss - every family counts the same, so soccer's ~100,000 matches do not
  drown the fights and the NFL games. Its difference from proportional is
  paired event by event; its standard error is clustered by day (the
  linearised variance of the weighted mean, summed by day).

  The rule. Z = 2.394 (two-sided 0.05 shared by the three rivals,
  Bonferroni). A method REPLACES proportional in the report column only if
    (a) it has the lowest score of the four in FIRST and in LAST3 (the same
        method in both), and
    (b) its difference from proportional plus Z standard errors is below
        zero in FIRST and in LAST3.
  Otherwise proportional stays, and the result says why. For two outcomes
  Shin's chances are the additive ones (devig.py), so those two differ
  only on soccer_1x2 and ufc_method (and where the additive floor binds).

  Reported, never gating: each family's score and difference per method
  and period with its interval; calibration-in-the-large per family,
  method and period - for each event's favourite (highest inverse price)
  and its longest price, the mean chance minus the share that happened;
  how many rows the additive floor touched (devig.additive_floored).

  Smallest detectable effect (G1-03, from --dry-run, which reads the
  prices only: the standard error of each rival's difference from
  proportional predicted from the chances alone, with proportional's own
  chances as the outcome chances - the multiclass form of
  scripts/power_check.predicted_se, the same family weights, clustered by
  day; 80% power at Z = 2.394):
    FIRST  additive 0.00266, power 0.00098, shin 0.00096 log loss
           (predicted SE 0.00082, 0.00030, 0.00030; 146,328 events)
    LAST3  additive 0.00845, power 0.00278, shin 0.00283
           (predicted SE 0.00261, 0.00086, 0.00088; 62,398 events)
  Additive's is wider because its floor binds on 247 events (mostly the
  six-way props' long prices), where it moves a chance most. Equal family
  weights cost power: the 408 LAST3 props fights weigh as much as the
  36,154 matches. The kind "parlays de-vig log loss" has no past effects
  (scripts/registered/registry.json): no yardstick to compare with. A
  method that misses by less than these is not shown to be no better.

  One run; the result file is never overwritten. The plan's text and the
  events file are hashed into devig_test_plan.sha256 at registration, and
  main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in devig_test_plan.sha256 and main() refuses to run
if it moves.

  Run once, 2026-12-23 (plan sha256 4132b02b6ab9, registered at 28afaca).
  Result in devig_test.json. VERDICT: PROPORTIONAL STAYS - no method has
  the lowest score in both periods, so nothing replaces proportional in
  any report column, and C1-16 and C1-17 read the proportional chance.
    FIRST  (146,328 events, 2,366 days): shin lowest, -0.00162 log loss
           against proportional (SE 0.00026; interval clears zero);
           additive -0.00154 (0.00063), power -0.00147 (0.00030).
    LAST3  (62,398 events, 1,013 days): power lowest, -0.00090 (SE
           0.00096; interval does not clear zero); shin -0.00065 (0.00094),
           additive +0.00177 (0.00235) - its floor on the 408 props fights.
  Reported, never gating: on soccer 1X2 all three rivals beat proportional
  in both periods (about -0.0006 a match, SE 0.0001-0.0002), and on the
  UFC moneylines too (power -0.0012 and -0.0028); proportional reads the
  favourite low in every family but the NFL moneylines' FIRST years (UFC
  moneyline favourites 1.7 and 3.8 points under the share that won). The
  test was not powered for LAST3's pooled score (its smallest detectable
  effect for power was 0.00278): the miss is not evidence that the
  proportional reading is as good, only that no single method won both
  periods by the rule fixed before the run.

    python parlays/engine/experiments/devig_test.py --build      the events file (prices and outcomes)
    python parlays/engine/experiments/devig_test.py --dry-run    the power line (prices only)
    python parlays/engine/experiments/devig_test.py --register   hash the plan and the events file
    python parlays/engine/experiments/devig_test.py              the test, once
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import devig as dv  # noqa: E402

DATA = ROOT / "parlays" / "data"
SOCCER_ENGINE = ROOT / "soccer" / "engine"
EVENTS = HERE / "devig_test_events.csv.gz"
PLAN_FILE = HERE / "devig_test_plan.sha256"
OUT = HERE / "devig_test.json"
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
PERIODS = {"first": ("2016-08-01", "2023-08-08"), "last3": ("2023-08-09", "2026-08-08")}
FAMILIES = ("ufc_moneyline", "nfl_moneyline", "nfl_lines", "soccer_1x2", "soccer_ou25", "ufc_method")
RIVALS = ("additive", "power", "shin")
Z = 2.394
POWER_Z = 0.841621
WIDE = 6
PRICE_COLS = [f"d{i}" for i in range(WIDE)]
EPS = 1e-12


# ---------------------------------------------------------------- registration

def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {"events": hashlib.sha256(EVENTS.read_bytes()).hexdigest()}


def check_plan(path=PLAN_FILE, register=False):
    current, inputs = plan_sha256(), input_hashes()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        moved = [k for k, v in stored["inputs"].items() if inputs.get(k) != v]
        if moved:
            raise SystemExit(f"input files moved since registration: {moved}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of devig_test plan_text() and of its events file, written before the run; "
                      "main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the events

def _period(day):
    for k, (lo, hi) in PERIODS.items():
        if lo <= day <= hi:
            return k
    return None


def _row(family, event, day, prices, outcome):
    r = {"family": family, "event": event, "day": day, "outcome": outcome}
    for i in range(WIDE):
        r[f"d{i}"] = float(prices[i]) if i < len(prices) else np.nan
    return r


def _two_way_file(name, family, key_cols=("key",)):
    d = pd.read_csv(DATA / name)
    out = []
    for r in d.itertuples():
        if r.result not in ("won", "lost"):
            continue
        pair = dv.two_way_from_pick(r.decimal, r.p_market)
        if pair is None:
            continue
        event = "|".join(str(getattr(r, k)) for k in key_cols)
        out.append(_row(family, event, r.day, pair, 0 if r.result == "won" else 1))
    return out


def _soccer_matches():
    sys.path.insert(0, str(SOCCER_ENGINE))
    import soccer_data as sd
    return sd.load_matches(leagues="all").set_index("match_id")


def build_events():
    """The events file (the plan's "The events"): one row per event with its
    decimal prices d0..d5 (NaN past its outcomes) and the index of what
    happened. Every price above 1.0; days in FIRST or LAST3 only."""
    rows = []
    rows += _two_way_file("legs_ufc.csv.gz", "ufc_moneyline")
    rows += _two_way_file("legs_nfl.csv.gz", "nfl_moneyline")
    rows += _two_way_file("legs_v2_nfl_lines.csv.gz", "nfl_lines", key_cols=("key", "bet"))
    m = _soccer_matches()
    s = pd.read_csv(DATA / "legs_v2_soccer.csv.gz")
    for r in s.itertuples():
        if r.key not in m.index:
            continue
        x = m.loc[r.key]
        pre = "avg_" if r.price_source == "pre" else "avgc_"
        prices = [x[f"{pre}h"], x[f"{pre}d"], x[f"{pre}a"]]
        res = {"H": 0, "D": 1, "A": 2}.get(x["result"])
        if res is None or any(pd.isna(p) for p in prices):
            continue
        rows.append(_row("soccer_1x2", r.key, r.day, prices, res))
    o = pd.read_csv(DATA / "legs_v2_ou25.csv.gz")
    for r in o.itertuples():
        if r.key not in m.index:
            continue
        x = m.loc[r.key]
        prices = [x["avg_o25"], x["avg_u25"]]
        if any(pd.isna(p) for p in prices) or pd.isna(x["hg"]) or pd.isna(x["ag"]):
            continue
        rows.append(_row("soccer_ou25", r.key, r.day, prices, 0 if x["hg"] + x["ag"] > 2.5 else 1))
    me = pd.read_csv(DATA / "legs_v2_ufc_method.csv.gz")
    for key, g in me.groupby("key", sort=True):
        g = g.sort_values(["corner", "bet_detail"])
        won = list(g["result"] == "won")
        if len(g) != 6 or sum(won) != 1:
            continue
        rows.append(_row("ufc_method", key, g["day"].iloc[0], g["decimal"].tolist(), won.index(True)))
    ev = pd.DataFrame(rows, columns=["family", "event", "day", "outcome"] + PRICE_COLS)
    ev = ev[ev["day"].map(_period).notna()]
    ok = (ev[PRICE_COLS].isna() | (ev[PRICE_COLS] > 1.0)).all(axis=1)
    ev = ev[ok].sort_values(["family", "day", "event"]).reset_index(drop=True)
    ev.to_csv(EVENTS, index=False, float_format="%.6g")
    return ev


def load_events(prices_only=False):
    cols = ["family", "event", "day"] + PRICE_COLS + ([] if prices_only else ["outcome"])
    ev = pd.read_csv(EVENTS, usecols=cols)   # --dry-run never reads "outcome"
    ev["period"] = ev["day"].map(_period)
    return ev


def chances(ev):
    pi = 1.0 / ev[PRICE_COLS].to_numpy(float)
    return {m: dv.devig_matrix(pi, m) for m in dv.METHODS}, pi


# ---------------------------------------------------------------- the measure

def weights(ev):
    """Each event's weight in the period score: 1 / (families x its family's
    events in the period)."""
    n = ev.groupby(["period", "family"])["event"].transform("count").to_numpy(float)
    fam = ev.groupby("period")["family"].transform("nunique").to_numpy(float)
    return 1.0 / (n * fam)


def clustered(d, w, ev):
    """(weighted mean, SE clustered by day) of per-event differences d in
    one period's rows: sum_i w_i d_i, and the linearised variance
    sum_days (sum_i in day w_i (d_i - its family's mean))^2."""
    d = np.asarray(d, float)
    fam_mean = pd.Series(d).groupby(ev["family"].to_numpy()).transform("mean").to_numpy()
    mean = float(np.sum(w * d))
    r = pd.Series(w * (d - fam_mean)).groupby(ev["day"].to_numpy()).sum().to_numpy()
    return mean, float(math.sqrt(np.sum(r ** 2)))


def predicted_se(p0, p1, q, w, ev):
    """The dry run's SE of sum_i w_i (loss(p1) - loss(p0)) predicted from
    chances alone (q the outcome chances): power_check.predicted_se's
    multiclass form - each event's expected difference and its variance
    under q, the expected parts centred on the family mean, by day."""
    lp0, lp1 = np.log(np.clip(p0, EPS, 1)), np.log(np.clip(p1, EPS, 1))
    dd = np.where(np.isnan(q), 0.0, lp0 - lp1)            # loss(p1) - loss(p0) for each outcome
    qq = np.nan_to_num(q)
    e = np.sum(qq * dd, axis=1)
    var = np.sum(qq * dd ** 2, axis=1) - e ** 2
    fam_mean = pd.Series(e).groupby(ev["family"].to_numpy()).transform("mean").to_numpy()
    by = pd.DataFrame({"day": ev["day"].to_numpy(), "v": w ** 2 * var, "c": w * (e - fam_mean)}).groupby("day").sum()
    return float(math.sqrt((by["v"] + by["c"] ** 2).sum()))


def dry_run():
    ev = load_events(prices_only=True)
    ch, _ = chances(ev)
    out = {"events": {p: {f: int(((ev["period"] == p) & (ev["family"] == f)).sum()) for f in FAMILIES}
                      for p in PERIODS}}
    for p in PERIODS:
        k = (ev["period"] == p).to_numpy()
        e = ev[k].reset_index(drop=True)
        w = weights(e)
        q = ch["proportional"][k]
        out[p] = {}
        for m in RIVALS:
            se = predicted_se(q, ch[m][k], q, w, e)
            out[p][m] = {"predicted_se": se, "smallest_detectable": (Z + POWER_Z) * se}
    _, pi = chances(ev)
    out["additive_floored"] = dv.additive_floored(pi)
    return out


def losses(ch, ev):
    idx = ev["outcome"].to_numpy(int)
    rows = np.arange(len(ev))
    return {m: -np.log(np.clip(p[rows, idx], EPS, 1)) for m, p in ch.items()}


def calibration(ch, pi, ev):
    """Per method: the favourite's and the longest price's mean chance less
    the share that happened."""
    fav = np.nanargmax(pi, axis=1)
    long_ = np.nanargmin(pi, axis=1)
    y = ev["outcome"].to_numpy(int)
    rows = np.arange(len(ev))
    out = {}
    for m, p in ch.items():
        out[m] = {"favourite": float(np.mean(p[rows, fav]) - np.mean(y == fav)),
                  "longest": float(np.mean(p[rows, long_]) - np.mean(y == long_))}
    return out


def judge():
    ev = load_events()
    ch, pi = chances(ev)
    L = losses(ch, ev)
    res = {"periods": {}, "families": {}, "calibration": {}}
    for p in PERIODS:
        k = (ev["period"] == p).to_numpy()
        e = ev[k].reset_index(drop=True)
        w = weights(e)
        score = {m: float(np.sum(w * L[m][k])) for m in dv.METHODS}
        diff = {}
        for m in RIVALS:
            mean, se = clustered(L[m][k] - L["proportional"][k], w, e)
            diff[m] = {"diff": mean, "se": se, "lo": mean - Z * se, "hi": mean + Z * se, "below_zero": mean + Z * se < 0}
        res["periods"][p] = {"events": int(k.sum()), "days": int(e["day"].nunique()), "score": score,
                             "lowest": min(score, key=score.get), "vs_proportional": diff}
        res["families"][p] = {}
        res["calibration"][p] = {}
        for f in FAMILIES:
            kf = k & (ev["family"] == f).to_numpy()
            ef = ev[kf].reset_index(drop=True)
            wf = np.full(int(kf.sum()), 1.0 / max(1, int(kf.sum())))
            fam = {"events": int(kf.sum()), "score": {m: float(np.mean(L[m][kf])) for m in dv.METHODS}}
            for m in RIVALS:
                mean, se = clustered(L[m][kf] - L["proportional"][kf], wf, ef)
                fam[m] = {"diff": mean, "se": se}
            res["families"][p][f] = fam
            res["calibration"][p][f] = calibration({m: c[kf] for m, c in ch.items()}, pi[kf], ef)
    lows = {res["periods"][p]["lowest"] for p in PERIODS}
    winner = next(iter(lows)) if len(lows) == 1 else None
    if winner is None:
        verdict, why = "proportional", "no method has the lowest score in both periods"
    elif winner == "proportional":
        verdict, why = "proportional", "proportional has the lowest score in both periods"
    elif all(res["periods"][p]["vs_proportional"][winner]["below_zero"] for p in PERIODS):
        verdict, why = winner, f"{winner} has the lowest score in both periods and beats proportional in both"
    else:
        verdict, why = "proportional", (f"{winner} has the lowest score in both periods but its interval "
                                        "against proportional does not clear zero in both")
    res["verdict"] = {"method": verdict, "replaces_proportional": verdict != "proportional", "why": why}
    res["additive_floored"] = dv.additive_floored(pi)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="write the events file (before registration)")
    ap.add_argument("--dry-run", action="store_true", help="the power line; reads prices only")
    ap.add_argument("--register", action="store_true", help="hash the plan and the events file (once)")
    a = ap.parse_args(argv)
    if a.build:
        ev = build_events()
        print(ev.groupby(["family"]).size().to_dict(), len(ev))
        return
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1))
        return
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    t0 = time.time()
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "z": Z,
              "periods_dates": PERIODS, "families": list(FAMILIES)}
    result.update(judge())
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps(result["verdict"]))
    for p in PERIODS:
        print(p, {m: round(v, 5) for m, v in result["periods"][p]["score"].items()},
              {m: (round(v["diff"], 5), round(v["se"], 5)) for m, v in result["periods"][p]["vs_proportional"].items()})


if __name__ == "__main__":
    main()
