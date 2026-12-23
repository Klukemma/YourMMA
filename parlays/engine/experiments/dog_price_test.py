"""C1-16: do longer underdogs lose more, within one sport? (Underdog ticket
v3's cap.) One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file fitted any
return on price.

  The question. The underdog ticket (sameday.py, UNDERDOG v2) draws one
  market underdog priced 2.00-4.00 by a lottery. Books are said to
  overprice longshots (the favourite-longshot bias): if, within a sport,
  the longer underdogs return less per unit, a v3 of the ticket could cap
  that sport's dog at 3.00 and pay less of that bias. Soccer is left out
  (its dogs are three-way and all 2.50+; the spec leaves it alone).

  What was seen before - PRIOR EXPOSURE. The improver counted dog singles
  by price band within each sport over all seasons (UFC -1.3% a unit at
  2.00-2.49, n 1,475, down to -22.8% at 3.50-4.00, n 411; NFL noisy), and
  sameday_backtest.json's dogs_by_price pools the sports. So the UFC
  direction was seen on these very rows before this plan: FIRST and LAST3
  are not out of sample. What would be new is the interval in each period.

  The rows. Per sport S in (UFC, NFL): every row of parlays/data/
  legs_dogs_{ufc,nfl}.csv.gz that is an underdog candidate as live takes
  it - sameday.dog() accepts it (the market's underdog, priced 2.00-4.00)
  and its shipped chance is at least sameday.DOG_FLOOR - with a won or lost
  result, dated in FIRST (2016-08-01..2023-08-08) or LAST3 (2023-08-09..
  2026-08-08). Its return: decimal - 1 if it won, -1 if it lost (one unit
  on the dog alone).

  The measure. Per sport and period, the ordinary least-squares slope of
  the return on ln(decimal), with its standard error clustered by day
  (the sandwich over days, no small-sample factor).

  The rule. A sport's dog is capped at DOG_CAP = 3.00 in a v3 only if its
  slope is below zero with the 95% interval (slope +/- 1.959964 SE) wholly
  below zero in FIRST and in LAST3. A sport that passes is then reported
  on a season of live dog singles (about 240 UFC dogs) before any v3
  replaces UNDERDOG v2 for new days - this test alone never changes a
  live ticket. A sport that fails keeps its 2.00-4.00 band.

  Reported, never gating: per sport and period the rows, the mean return,
  the mean return and market chance by price band (2.00-2.49, 2.50-2.99,
  3.00-3.49, 3.50-4.00), and the same slope with the price-implied return
  (p_market x decimal - 1) in place of the realised one - outcome-free,
  what the proportional no-vig says the bias is (C1-18 kept proportional).

  Smallest detectable effect (G1-03, from --dry-run, which reads the
  prices only: the slope's standard error predicted with each dog's
  return variance decimal^2 q (1 - q) at its no-vig chance q, clustered
  by day; 80% power at 1.959964 two-sided):
    UFC  FIRST 0.412 (SE 0.147, 2,586 rows)   LAST3 0.743 (SE 0.265, 729)
    NFL  FIRST 0.532 (SE 0.190, 1,481 rows)   LAST3 0.798 (SE 0.285, 665)
  in return per unit of ln(price). Going from a 2.25 dog to a 3.75 dog is
  0.51 of ln(price), so UFC FIRST can see a slope that costs about 21
  points of return across the band, LAST3 about 38; the NFL about 27 and
  41. The spec's UFC figures (about -21 points across the band) sit at
  FIRST's limit and well under LAST3's: a fail in LAST3 is not
  evidence that the gradient is absent. The kind "underdog price slope"
  has no past effects in scripts/registered/registry.json: no yardstick.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into dog_price_test_plan.sha256 at registration,
  and main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in dog_price_test_plan.sha256 and main() refuses to
run if it moves.

  Run once, 2026-12-23 (plan sha256 in dog_price_test_plan.sha256,
  registered at the commit "Register C1-16"). Result in dog_price_test.json.
  VERDICT: NO SPORT CAPPED - no underdog v3 is built.
    UFC  FIRST slope -0.248 (SE 0.148; -0.537 to +0.042): does not clear.
         LAST3 slope -0.487 (SE 0.196; -0.871 to -0.103): clears.
    NFL  FIRST slope -0.334 (SE 0.184; -0.695 to +0.026): does not clear.
         LAST3 slope +0.218 (SE 0.301; -0.372 to +0.808).
  Reported, never gating: UFC dog singles returned -2.0% at 2.00-2.49 and
  -14.9% at 3.50-4.00 in FIRST (-8.2% and -46.0% in LAST3, 266 and 109
  rows); the price-implied slope is about zero in every cell (+0.003 UFC
  FIRST), so the proportional no-vig sees no bias where the outcomes lean
  to one. UFC's direction held in both periods, but FIRST's interval
  reaches zero, as the power line warned a gradient of this size might:
  this is not evidence that UFC longshots are fairly priced.

    python parlays/engine/experiments/dog_price_test.py --dry-run    the power line (prices only)
    python parlays/engine/experiments/dog_price_test.py --register   hash the plan and inputs (once)
    python parlays/engine/experiments/dog_price_test.py              the test, once
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import sameday as sdy  # noqa: E402

DATA = HERE.parents[1] / "data"
PLAN_FILE = HERE / "dog_price_test_plan.sha256"
OUT = HERE / "dog_price_test.json"
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
PERIODS = {"first": ("2016-08-01", "2023-08-08"), "last3": ("2023-08-09", "2026-08-08")}
SPORTS = {"UFC": "legs_dogs_ufc.csv.gz", "NFL": "legs_dogs_nfl.csv.gz"}
DOG_CAP = 3.00
BANDS = (("2.00-2.49", 2.00, 2.50), ("2.50-2.99", 2.50, 3.00), ("3.00-3.49", 3.00, 3.50), ("3.50-4.00", 3.50, 4.0001))
Z, POWER_Z = 1.959964, 0.841621


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    out = {n: hashlib.sha256((DATA / n).read_bytes()).hexdigest() for n in SPORTS.values()}
    out["sameday.py"] = hashlib.sha256((HERE.parent / "sameday.py").read_bytes()).hexdigest()
    return out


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
              "note": "sha256 of dog_price_test plan_text(), of its dog files and of sameday.py, written "
                      "before the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def period_of(day):
    return next((k for k, (lo, hi) in PERIODS.items() if lo <= day <= hi), None)


def rows(sport, outcomes=True):
    """The plan's rows for one sport: day, period, decimal, q (no-vig), and
    with outcomes the return."""
    d = pd.read_csv(DATA / SPORTS[sport])
    out = []
    for r in d.itertuples():
        if r.result not in ("won", "lost") or period_of(r.day) is None:
            continue
        c = sdy.dog(sport, r.key, r.day, r.event, r.pick, r.p, r.decimal, r.p_market, r.lot_key)
        if c is None or c["p"] < sdy.DOG_FLOOR:
            continue
        row = {"day": r.day, "period": period_of(r.day), "decimal": c["decimal"], "q": c["p_market"]}
        if outcomes:
            row["ret"] = c["decimal"] - 1.0 if r.result == "won" else -1.0
        out.append(row)
    return pd.DataFrame(out)


def slope(y, x, days):
    """OLS slope of y on x and its day-clustered (sandwich) SE."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xc = x - x.mean()
    sxx = float(np.sum(xc ** 2))
    b = float(np.sum(xc * (y - y.mean())) / sxx)
    e = (y - y.mean()) - b * xc
    s = pd.Series(xc * e).groupby(np.asarray(days)).sum().to_numpy()
    return b, float(math.sqrt(np.sum(s ** 2)) / sxx)


def predicted_slope_se(r):
    """The slope's SE predicted from prices alone: each return's variance
    d^2 q (1 - q), clustered by day."""
    x = np.log(r["decimal"].to_numpy())
    xc = x - x.mean()
    v = r["decimal"].to_numpy() ** 2 * r["q"].to_numpy() * (1 - r["q"].to_numpy())
    by = pd.Series(xc ** 2 * v).groupby(r["day"].to_numpy()).sum().to_numpy()
    return float(math.sqrt(by.sum()) / np.sum(xc ** 2))


def dry_run():
    out = {}
    for s in SPORTS:
        r = rows(s, outcomes=False)
        out[s] = {}
        for p in PERIODS:
            rp = r[r["period"] == p]
            se = predicted_slope_se(rp)
            out[s][p] = {"rows": int(len(rp)), "predicted_se": se, "smallest_detectable": (Z + POWER_Z) * se}
    return out


def judge():
    res = {"sports": {}}
    for s in SPORTS:
        r = rows(s)
        res["sports"][s] = {}
        for p in PERIODS:
            rp = r[r["period"] == p]
            x = np.log(rp["decimal"].to_numpy())
            b, se = slope(rp["ret"], x, rp["day"])
            bi, sei = slope(rp["q"] * rp["decimal"] - 1, x, rp["day"])
            bands = {}
            for name, lo, hi in BANDS:
                g = rp[(rp["decimal"] >= lo) & (rp["decimal"] < hi)]
                bands[name] = {"rows": int(len(g)), "mean_return": float(g["ret"].mean()) if len(g) else None,
                               "mean_q": float(g["q"].mean()) if len(g) else None,
                               "won": int((g["ret"] > 0).sum())}
            res["sports"][s][p] = {"rows": int(len(rp)), "days": int(rp["day"].nunique()),
                                   "mean_return": float(rp["ret"].mean()), "slope": b, "se": se,
                                   "lo": b - Z * se, "hi": b + Z * se, "below_zero": b + Z * se < 0,
                                   "implied_slope": bi, "implied_se": sei, "bands": bands}
        res["sports"][s]["cap"] = all(res["sports"][s][p]["below_zero"] for p in PERIODS)
    res["capped"] = [s for s in SPORTS if res["sports"][s]["cap"]]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power line; reads prices only")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once)")
    a = ap.parse_args(argv)
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1))
        return
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    res = judge()
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "z": Z, "cap": DOG_CAP,
              "periods_dates": PERIODS, **res, "plan_sha256": stored["sha256"],
              "plan_registered_at": stored["registered_at"], "inputs": stored["inputs"], "plan": plan_text()}
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print("capped:", res["capped"])
    for s in SPORTS:
        for p in PERIODS:
            v = res["sports"][s][p]
            print(s, p, v["rows"], round(v["slope"], 3), round(v["se"], 3), round(v["lo"], 3), round(v["hi"], 3),
                  "implied", round(v["implied_slope"], 3))


if __name__ == "__main__":
    main()
