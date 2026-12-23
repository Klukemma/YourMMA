"""C1-17: LIKELIEST v3 - the same-day ticket that pays the least margin, and
"skip today" on the costliest days. One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file built any v3
ticket or computed any v3 return.

  The question. With no proven edge the bookmaker's margin is the one cost
  that is certain. LIKELIEST v2 picks the in-band combination with the
  highest product of chances; LIKELIEST v3 (sameday.py's "LIKELIEST v3",
  build_likeliest_v3) picks, from the same pool and band, the one with the
  highest price-implied return (its legs' no-vig chances times its
  multiplier), and skips the days whose best ticket is among the costliest.
  Does that lower the margin paid per ticket kept, without giving up most
  days or losing much in realised return?

  What was seen before. LIKELIEST v2's record (sameday_backtest.json "v2":
  -4.4% a ticket realised, -15.3% by the prices, 2,690 tickets) and the
  spec's figures (price-implied returns of about -11% to -24% a ticket by
  league and legs). C1-18 (devig_test.json) kept the proportional no-vig,
  so v3 ranks by it. No v3 ticket has been built.

  The days. Every ET day 2016-08-01..2026-08-08 whose v2 legs exist
  (sameday_backtest.load_v2 / v2_days, the shipped league set: every
  league in the app), in FIRST (2016-08-01..2023-08-08) and LAST3
  (2023-08-09..2026-08-08). Each day: v2 = sameday.build_likeliest_v2 on
  the day's winner legs; v3 = sameday.build_likeliest_v3 on the same legs
  with skip_at=None (the unskipped best ticket).

  The skip line. SKIP_AT = numpy.quantile (default linear) at SKIP_SHARE =
  0.20 of the v3 tickets' price-implied returns over the FIRST days with a
  v3 ticket. A day whose v3 ticket's price-implied return is under SKIP_AT
  is skipped (v3 has no ticket that day). Chosen on FIRST only.

  The measure, per period. I_v2: the mean price-implied return of the v2
  tickets; I_v3: the mean price-implied return of the v3 tickets kept (not
  skipped); GAIN = I_v3 - I_v2; COVERAGE = days with a kept v3 ticket over
  days with a v2 ticket.

  The rule. v3 PASSES only if all three hold:
    (a) GAIN >= 0.01 (one point) in FIRST and in LAST3;
    (b) COVERAGE >= 0.70 in FIRST and in LAST3;
    (c) the guard, over FIRST and LAST3 together: on the days with a kept
        v3 ticket and a v2 ticket, the realised profit of v3 less v2 (1
        unit each, settled at the prices on file, void legs paying 1.0),
        mean - 1.644854 x its standard error (days independent) above -0.08.
  (a) and (b) read no outcome; (c) is a guard against a large realised
  loss, not a claimed gain. If v3 passes, SKIP_AT is written into
  sameday.py and LIKELIEST v3 replaces LIKELIEST v2 for days built after
  it ships; every v2 ticket already logged and v2's measured record stay.
  If it fails, sameday.py keeps SKIP_AT = None, nothing live builds v3,
  and the result is written down.

  Reported, never gating: the realised record of each (tickets, hit rate,
  return with the backtest's day bootstrap) in each period; the share of
  days where v3 and v2 are the same ticket; legs per ticket; the sports
  mixed; the skipped days' mean price-implied return. Stake's margins are
  not the average book's (est.): a lower margin on file is a lower margin
  at Stake only as far as Stake prices like the market.

  Smallest detectable effect (G1-03). (a) and (b) are not sampling
  tests: they are read off the prices on every day. The guard (c): from
  --dry-run, which builds the tickets but reads no result and prints no
  return - the variance of each day's paired profit difference predicted
  from the legs' no-vig chances (the two tickets' win chances and their
  joint chance from the legs they share). 2,690 days have a v2 ticket and
  v3 has one on the same 2,690 days: predicted SE 0.0279 over all of them,
  about 0.0312 once the skip removes a fifth (0.0279 / sqrt(0.8)). A true
  difference of 0 clears the -0.08 bound with 80% power when the SE is
  under 0.08 / (1.644854 + 0.841621) = 0.0322: the guard is just powered
  for no difference (about 82% at 0.0312), about 61% for a true loss of
  2 points, and a true loss of 4 points or more fails more often than it
  passes. A guard fail at a small true loss is not evidence of one. The kind
  "same-day ticket realised return" has no past effects in
  scripts/registered/registry.json: no yardstick.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into sameday_v3_test_plan.sha256 at registration,
  and main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in sameday_v3_test_plan.sha256 and main() refuses to
run if it moves.

  Run once, 2026-12-23 (plan sha256 abc3e5481a71, registered at the
  commit "Register C1-17"). Result in sameday_v3_test.json. VERDICT: FAIL -
  coverage in LAST3. v3 does not ship: sameday.py keeps SKIP_AT = None and
  nothing live builds it.
    SKIP_AT from FIRST: -0.1608 (the 20% costliest of 1,901 v3 days).
    FIRST  gain +3.2 points (v2 -14.9% by the prices, v3 kept -11.6%),
           coverage 80.0% (1,521 of 1,901 days): both met.
    LAST3  gain +4.3 points (v2 -16.4%, v3 kept -12.1%), coverage 68.3%
           (539 of 789 days): under 70% - the last three years' tickets
           were costlier, so the FIRST line skipped a third of them.
    Guard  +0.9 points realised (v3 less v2, 2,060 paired days, SE 3.3;
           90% lower bound -4.6, above -8): met.
  Reported, never gating: v3 kept 2.5 legs a ticket against v2's 3.0 and
  was v2's ticket on about a quarter of the days; realised, v2 -2.4% and
  v3 -3.1% in FIRST, v2 -9.2% and v3 -6.8% in LAST3, every interval
  spanning zero. The margin gain is real on the prices on file; the rule
  failed only its coverage bar, which was fixed before the run and is not
  moved after it. A new version with another skip share would be a new
  plan, judged on days it has not seen.

    python parlays/engine/experiments/sameday_v3_test.py --dry-run    counts and the guard's power (no return)
    python parlays/engine/experiments/sameday_v3_test.py --register   hash the plan and inputs (once)
    python parlays/engine/experiments/sameday_v3_test.py              the test, once
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sameday as sdy  # noqa: E402
import sameday_backtest as sb  # noqa: E402

PLAN_FILE = HERE / "sameday_v3_test_plan.sha256"
OUT = HERE / "sameday_v3_test.json"
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
PERIODS = {"first": sb.DOG_PERIODS["first"], "last3": sb.DOG_PERIODS["last_3_years"]}
GAIN_MIN, COVERAGE_MIN, GUARD = 0.01, 0.70, -0.08
Z90, POWER_Z = 1.644854, 0.841621
INPUT_FILES = [f"{name}.csv.gz" for files in sb.V2_SOURCES.values() for name, _ in files]


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    out = {n: hashlib.sha256((sb.DATA / n).read_bytes()).hexdigest() for n in INPUT_FILES}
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
              "note": "sha256 of sameday_v3_test plan_text(), of its input leg files and of sameday.py, "
                      "written before the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the days

_W = {}


def _day(day):
    W = _W[day]
    return day, sdy.build_likeliest_v2(W), sdy.build_likeliest_v3(W, skip_at=None)


def build_days():
    """[(day, v2 ticket or None, v3 ticket or None)] over every day of both
    periods with winner legs."""
    lo, hi = PERIODS["first"][0], PERIODS["last3"][1]
    frames = sb.load_v2(lo, hi)
    days = sb.v2_days(frames)
    _W.clear()
    _W.update({d: w for d, (w, _, _) in days.items() if w})
    with mp.get_context("fork").Pool(sb.WORKERS_V2) as pool:
        return pool.map(_day, sorted(_W), chunksize=16)


def period_of(day):
    return next((k for k, (lo, hi) in PERIODS.items() if lo <= day <= hi), None)


def _keys(t):
    return {l["key"] + "|" + str(l.get("bet")) + "|" + str(l["pick"]): l for l in t["legs"]}


def pair_var(a, b):
    """The variance of b's profit less a's (1 unit each) predicted from the
    legs' no-vig chances alone: each ticket wins with the product of its
    legs' chances, both with the product over the legs of either (a shared
    leg counted once)."""
    ka, kb = _keys(a), _keys(b)
    qa, qb = a["p_market"], b["p_market"]
    qab = float(np.prod([l["p_market"] for l in {**ka, **kb}.values()]))
    ma, mb = a["multiplier"], b["multiplier"]
    return mb * mb * qb * (1 - qb) + ma * ma * qa * (1 - qa) - 2 * ma * mb * (qab - qa * qb)


def dry_run(out):
    """Counts and the guard's predicted SE; no return of any kind."""
    both = [(a, b) for _, a, b in out if a is not None and b is not None]
    v = [pair_var(a, b) for a, b in both]
    se = math.sqrt(sum(v)) / len(v) if v else None
    return {"days": len(out), "days_v2": sum(a is not None for _, a, _ in out),
            "days_v3": sum(b is not None for _, _, b in out), "pairs": len(both),
            "predicted_se_all_pairs": se,
            "predicted_se_after_skip": se / math.sqrt(1 - sdy.SKIP_SHARE) if se else None,
            "se_needed_for_80pct_power": -GUARD / (Z90 + POWER_Z)}


# ---------------------------------------------------------------- the measure

def _record(ts):
    s = sb.record(ts)
    prof = [sb.profit(t) for t in ts if sb.profit(t) is not None]
    s["boot"] = sb.boot(prof)
    return s


def judge(out):
    v3_first = [sdy.implied_return(b) for d, _, b in out if b is not None and period_of(d) == "first"]
    skip_at = float(np.quantile(v3_first, sdy.SKIP_SHARE))
    res = {"skip_at": skip_at, "skip_share": sdy.SKIP_SHARE, "periods": {}}
    diffs = []
    for p in PERIODS:
        rows = [(d, a, b) for d, a, b in out if period_of(d) == p]
        v2 = [a for _, a, _ in rows if a is not None]
        v3_all = [b for _, _, b in rows if b is not None]
        kept = [b for b in v3_all if sdy.implied_return(b) >= skip_at]
        skipped = [b for b in v3_all if sdy.implied_return(b) < skip_at]
        i2 = float(np.mean([sdy.implied_return(t) for t in v2]))
        i3 = float(np.mean([sdy.implied_return(t) for t in kept]))
        same = sum(1 for _, a, b in rows if a is not None and b is not None and set(_keys(a)) == set(_keys(b)))
        res["periods"][p] = {
            "days_v2": len(v2), "days_v3": len(v3_all), "kept": len(kept), "skipped": len(skipped),
            "implied_v2": i2, "implied_v3_kept": i3, "gain": i3 - i2, "coverage": len(kept) / len(v2),
            "implied_skipped": float(np.mean([sdy.implied_return(t) for t in skipped])) if skipped else None,
            "same_ticket_share": same / max(1, sum(1 for _, a, b in rows if a is not None and b is not None)),
            "legs_v2": float(np.mean([t["n_legs"] for t in v2])), "legs_v3": float(np.mean([t["n_legs"] for t in kept])),
            "record_v2": _record(v2), "record_v3_kept": _record(kept),
            "gain_ok": i3 - i2 >= GAIN_MIN, "coverage_ok": len(kept) / len(v2) >= COVERAGE_MIN}
        for _, a, b in rows:
            if a is not None and b is not None and sdy.implied_return(b) >= skip_at:
                pa, pb = sb.profit(a), sb.profit(b)
                if pa is not None and pb is not None:
                    diffs.append(pb - pa)
    d = np.asarray(diffs, float)
    mean, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    res["guard"] = {"pairs": len(d), "mean": mean, "se": se, "lower_90": mean - Z90 * se, "bound": GUARD,
                    "ok": mean - Z90 * se > GUARD}
    ok = all(res["periods"][p]["gain_ok"] and res["periods"][p]["coverage_ok"] for p in PERIODS) and res["guard"]["ok"]
    failed = [f"{w} in {p}" for p in PERIODS for w, k in (("gain", "gain_ok"), ("coverage", "coverage_ok"))
              if not res["periods"][p][k]] + ([] if res["guard"]["ok"] else ["the realised-return guard"])
    res["verdict"] = {"pass": ok, "failed": failed}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="counts and the guard's power; no return")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    if a.dry_run:
        print(json.dumps(dry_run(build_days()), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    t0 = time.time()
    res = judge(build_days())
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "periods_dates": PERIODS,
              **res, "seconds": round(time.time() - t0, 1), "plan_sha256": stored["sha256"],
              "plan_registered_at": stored["registered_at"], "inputs": stored["inputs"], "plan": plan_text()}
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps(res["verdict"]), json.dumps(res["guard"]))
    for p, v in res["periods"].items():
        print(p, {k: v[k] for k in ("days_v2", "kept", "implied_v2", "implied_v3_kept", "gain", "coverage")})


if __name__ == "__main__":
    main()
