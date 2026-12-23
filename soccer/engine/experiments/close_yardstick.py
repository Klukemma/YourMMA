"""Is the debiased closing price a less noisy yardstick than results?
(E1-11, stage 1) One pre-registered check on DEV, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before any candidate or
distortion was scored against the closing price.

  The question. Every 1X2 candidate for the pick has died at 0.5 to 1.7
  standard errors on results. A forecast's distance to the closing price is
  the usual way to judge skill with fewer matches - but the close carries
  the biases the pick corrects. Would a yardstick built on the close, put
  through the pick's own kind of recalibration first, see small real
  differences with fewer matches than results, and point the right way?

  The rows. DEV only: every match of the 22 European divisions
  (soccer_data.MAIN) in seasons 2012 to 2015 (2012-13 to 2015-16; Pinnacle's
  closing price starts in 2012-13) with a result, the full pre-match average
  price and the full Pinnacle closing price (psc_h, psc_d, psc_a). The
  frame: soccer_data.load_matches(leagues=MAIN), seasons up to 2015 (no
  CONFIRM season is loaded).

  The yardstick c*. Pinnacle's close with its margin removed (1/price over
  their sum), recalibrated as the pick is - p proportional to
  q^beta * exp(c) - with one (beta, c_draw, c_away) for the 22 divisions,
  fitted on the results of the OTHER three seasons of 2012-2015 (leave one
  season out: no closing price exists before 2012-13; c* is a yardstick,
  never a forecast, and no CONFIRM season enters it). For a forecast p, its
  score on a match is the cross-entropy -sum_k c*_k log p_k; on results,
  its log loss.

  The comparisons. Each is a forecast against a reference on the same rows;
  per match, d_r = log loss difference (forecast less reference) and d_c =
  cross-entropy difference against c*.
    Candidates (the ones already built, each against the pick it was built
    against - soccer_model.pick, the top five's - on its own rows, the top
    five's 2012-2015 matches it has a number for):
      lo_d   experiments/draws_from_goals.py, CHOSEN
      dmax   experiments/price_dispersion.py, CHOSEN
    Distortions of the shipped pick (soccer_model.pick_leagues with
    soccer_leagues.PICK_WEIGHTS and its raw leagues, every row):
      draw +1   p_d + 0.01, home and away scaled to keep the sum 1
      draw -1   p_d - 0.01, the same
      beta +0.03   p_k proportional to p_k * q_k^0.03 (q the no-vig
                   pre-match average): the recalibration's beta 0.03 higher
      beta -0.03   p_k proportional to p_k * q_k^-0.03
  The measures. For each comparison: the mean of d_r and of d_c, each with
  its standard error clustered by ISO week of the match date; the NOISE
  RATIO = SE(d_r) / SE(d_c); and the matches each needs to see the mean at
  1.96 standard errors, from the per-match standard deviations: n_r =
  (1.96 sd_r / mean_r)^2 where mean_r > 0, n_c likewise (infinite where the
  mean is not above 0).

  The rule. PASS when BOTH: (a) the noise ratio is at least 3 for each of
  the two candidates; and (b) for each of the four distortions, the
  yardstick points the right way - mean d_c > 0 (the distortion is worse)
  with its lower 95% bound above 0 on the full rows - and sees it with
  fewer matches than results do (n_c < n_r). Anything else fails. Reported
  beside it, deciding nothing: each comparison's mean d_r and d_c side by
  side (whether the yardstick's mean sits within results' 95% interval),
  the noise ratio of the distortions, and c*'s fitted weights per season.

  If it passes: the yardstick may be used as a registered SECOND criterion
  of later 1X2 tests (never the only one), and stage 2 (E1-12's part) may
  be planned. After July 2025 Pinnacle's close is stale, so a later use
  must swap in the average close, or the Betfair Exchange's (stored since
  2026-12-23) where a league has it on 95% of rows with an overround of
  0.99-1.03 - checked again before that use. If it fails: nothing uses it;
  the README says so with these numbers. Either way no pick changes.

  Smallest detectable effect: on results, 0.00037 a match in log loss at
  the full rows (29,637), at 80% power and 5% two-sided - from --dry-run,
  which scores no result: power_check's predicted standard error (three
  outcomes, clustered by week; 0.00013) of the draw +1 distortion against
  the pick, outcomes drawn from the pick. The yardstick's own power is
  what this check measures.

POST-REGISTRATION NOTES - below this line; the hashed plan ends above.

  2026-12-23, run once (close_yardstick.json): PASS on the rule, 29,637
  rows. Noise ratio 23.3 for lo_d and 14.6 for dmax (7,302 top-five rows
  each); 8.1 to 13.2 for the distortions. Each distortion is worse on the
  yardstick with its bound above 0, and it needs 12 to 2,752 matches to see
  one where results need 15,411 to 1.5 million.

  The warning that comes with it, which the rule did not test: on lo_d the
  yardstick and results DISAGREE. Results say lo_d is better (-0.00035,
  SE 0.00031); the yardstick says it is worse (+0.00025, SE 0.000013),
  outside results' 95% interval. That is the critique's worry in the
  flesh: a candidate that moves the draw away from where the close puts it
  is scored down by a yardstick built on the close, recalibrated or not.
  So it stays what the plan says - a second criterion, never the only one -
  and a later test that uses it must also report results, and say which
  way each points. c*'s weights per held-out season: beta 1.044-1.061,
  c_draw 0.035-0.049, c_away 0.011-0.031.
"""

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

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE.parents[1] / "scripts"))

import soccer_backtest as bt                     # noqa: E402
import soccer_data as sd                         # noqa: E402
import soccer_model as sm                        # noqa: E402

PLAN_START = "PRE-REGISTERED PLAN"
PLAN_END = "POST-REGISTRATION NOTES"
PLAN_FILE = Path(__file__).with_name("close_yardstick_plan.sha256")
OUT = Path(__file__).with_suffix(".json")

SEASONS = (2012, 2013, 2014, 2015)
Z = 1.959964
RATIO = 3.0
SIDES = ["p_h", "p_d", "p_a"]
PS = ["psc_h", "psc_d", "psc_a"]


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def check_plan(path=PLAN_FILE, register=False):
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": {"seasons": list(SEASONS), "leagues": list(sd.MAIN)},
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of close_yardstick plan_text(), written before any comparison was scored "
                      "against the close; main() refuses to run if it moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- pieces

def load():
    m = sd.load_matches(leagues=list(sd.MAIN))
    return m[m["season"] <= max(SEASONS)].reset_index(drop=True)


def no_vig(m, cols):
    x = m[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    inv = 1.0 / x
    q = inv / inv.sum(axis=1, keepdims=True)
    return pd.DataFrame(q, index=m.index, columns=SIDES)


def rows_of(m):
    q = sm.market_price(m)[0]
    return (m["league"].isin(sd.MAIN) & m["season"].isin(SEASONS) & m["result"].isin(bt.RESULTS)
            & q.notna().all(axis=1) & no_vig(m, PS).notna().all(axis=1)
            & (m[PS].apply(pd.to_numeric, errors="coerce") > 1).all(axis=1))


def yardstick(m, rows):
    """c*: Pinnacle's close, no-vig, recalibrated with weights fitted on the
    other three seasons' results (leave one season out)."""
    ps = no_vig(m, PS)
    out = pd.DataFrame(np.nan, index=m.index, columns=SIDES)
    weights = {}
    for s in SEASONS:
        tr = rows & (m["season"] != s)
        te = rows & (m["season"] == s)
        w = sm.fit_recalibration(ps[tr], m.loc[tr, "result"])
        weights[s] = [round(v, 5) for v in w]
        out[te] = sm.recalibrate(ps[te], w).to_numpy()
    return out, weights


def shipped(m):
    import soccer_leagues as slg
    nan = pd.DataFrame(np.nan, index=m.index, columns=SIDES)
    p, _ = sm.pick_leagues(m, nan, list(sd.MAIN), slg.PICK_WEIGHTS, raw=slg.raw_leagues(list(sd.MAIN)))
    return p[SIDES]


def draw_shift(p, delta):
    x = p.to_numpy(float).copy()
    d = np.clip(x[:, 1] + delta, 1e-6, 1 - 1e-6)
    rest = (1 - d) / (x[:, 0] + x[:, 2])
    x[:, 0] *= rest
    x[:, 2] *= rest
    x[:, 1] = d
    return pd.DataFrame(x, index=p.index, columns=SIDES)


def beta_shift(p, q, delta):
    x = p.to_numpy(float) * np.power(np.clip(q.to_numpy(float), 1e-9, 1), delta)
    return pd.DataFrame(x / x.sum(axis=1, keepdims=True), index=p.index, columns=SIDES)


def week(dates):
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    return (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d").to_numpy()


def clustered(x, groups):
    x = np.asarray(x, float)
    n, mean = len(x), float(np.mean(x))
    g = pd.Series(x - mean).groupby(np.asarray(groups)).sum()
    G = len(g)
    se = float(np.sqrt((g ** 2).sum() * G / (G - 1)) / n)
    return {"n": n, "weeks": G, "mean": mean, "se": se, "sd": float(np.std(x, ddof=1)),
            "lo": mean - Z * se, "hi": mean + Z * se}


def needed(s):
    """Matches needed to see the mean at 1.96 SE (None: never - mean not above 0)."""
    return None if s["mean"] <= 0 else (Z * s["sd"] / s["mean"]) ** 2


def fewer(n_c, n_r):
    return n_c is not None and (n_r is None or n_c < n_r)


def compare(f, ref, cstar, y, dates):
    fv, rv, cv = (np.clip(a.to_numpy(float), 1e-12, 1) for a in (f, ref, cstar))
    idx = np.arange(len(y))
    d_r = -np.log(fv[idx, y]) + np.log(rv[idx, y])
    d_c = -(cv * np.log(fv)).sum(axis=1) + (cv * np.log(rv)).sum(axis=1)
    w = week(dates)
    r, c = clustered(d_r, w), clustered(d_c, w)
    return {"results": r, "yardstick": c, "noise_ratio": r["se"] / c["se"],
            "n_results": needed(r), "n_yardstick": needed(c),
            "yardstick_mean_in_results_ci": bool(r["lo"] <= c["mean"] <= r["hi"])}


def judge(cmp):
    cands = {k: v for k, v in cmp.items() if k in ("lo_d", "dmax")}
    dist = {k: v for k, v in cmp.items() if k not in cands}
    a = all(v["noise_ratio"] >= RATIO for v in cands.values()) and len(cands) == 2
    b = {k: bool(v["yardstick"]["mean"] > 0 and v["yardstick"]["lo"] > 0 and fewer(v["n_yardstick"], v["n_results"]))
         for k, v in dist.items()}
    return {"verdict": "PASS" if a and all(b.values()) and len(b) == 4 else "FAIL",
            "a_noise_ratio_candidates": {k: v["noise_ratio"] for k, v in cands.items()}, "a_passes": a,
            "b_right_direction": b}


def run(m):
    from experiments import draws_from_goals as dg
    from experiments import price_dispersion as pd_
    rows = rows_of(m)
    cstar, weights = yardstick(m, rows)
    y = bt.outcome_index(m["result"]).to_numpy()
    out = {}
    q = sm.market_price(m)[0]
    pick = shipped(m)
    ok = rows & pick.notna().all(axis=1)
    sel = ok.to_numpy()
    for name, f in (("draw +1", draw_shift(pick, 0.01)), ("draw -1", draw_shift(pick, -0.01)),
                    ("beta +0.03", beta_shift(pick, q, 0.03)), ("beta -0.03", beta_shift(pick, q, -0.03))):
        out[name] = compare(f[sel], pick[sel], cstar[sel], y[sel].astype(int), m.loc[sel, "date"])
    for name, mod in (("lo_d", dg), ("dmax", pd_)):
        cand = mod.predict_walk_forward(m)[SIDES]
        ref = mod.shipped_pick(m)
        s = (rows & m["league"].isin(sd.TOP) & cand.notna().all(axis=1) & ref.notna().all(axis=1)).to_numpy()
        out[name] = compare(cand[s], ref[s], cstar[s], y[s].astype(int), m.loc[s, "date"])
    return out, weights, int(sel.sum())


def predicted_se3(p0, p1, q, events):
    p0, p1, q = (np.clip(np.asarray(x, float), 1e-12, 1) for x in (p0, p1, q))
    dl = np.log(p0 / p1)
    e = (q * dl).sum(axis=1)
    v = (q * dl ** 2).sum(axis=1) - e ** 2
    t = pd.DataFrame({"g": list(events), "v": v, "c": e - e.mean()}).groupby("g").sum()
    return float(math.sqrt((t["v"] + t["c"] ** 2).sum()) / len(e))


def dry_run():
    """The results-side smallest detectable effect: draw +1 against the
    pick, outcomes drawn from the pick. Reads no result for scoring (the
    pick's own walk-forward fit reads earlier results, as always)."""
    import power_check
    m = load()
    rows = rows_of(m)
    pick = shipped(m)
    sel = (rows & pick.notna().all(axis=1)).to_numpy()
    p = pick[sel]
    se = predicted_se3(p.to_numpy(), draw_shift(p, 0.01).to_numpy(), p.to_numpy(), week(m.loc[sel, "date"]))
    return {"rows": int(sel.sum()), "predicted_se": se, "smallest_detectable_effect": power_check.mde(se, 0.05)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this check runs once")
    t0 = time.time()
    m = load()
    cmp, weights, n = run(m)
    result = dict(judge(cmp), comparisons=cmp, yardstick_weights=weights, rows=n,
                  generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"], json.dumps({k: (v["noise_ratio"], v["yardstick"]["mean"], v["results"]["mean"])
                                         for k, v in cmp.items()}))


if __name__ == "__main__":
    main()
