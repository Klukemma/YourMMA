"""Wind and passing yards (F1-12, step 1): does the game's recorded wind
make the passing-yards projection better? One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-22, before this file computed any
error of any projection that reads wind.

  The question. nfl_props projects a starting quarterback's passing yards
  with a ridge that reads no weather. Adding the game's wind: is the
  projection closer to what he threw?

  UPPER BOUND, NOT A LIVE RULE. The wind is the schedule's recorded game
  condition (nflverse games.csv, from the game's own report), not a
  forecast that existed before kickoff. A forecast knows less, so a live
  version can do no better than this. A pass ships nothing: it only earns
  step 2 (a daily store of free Open-Meteo forecasts before each kickoff
  and a backfill of day-ahead forecasts for 2024-2026), after which the
  forecast version must pass this same rule. A fail closes the weather
  question for passing yards.

  What was seen before. nfl/VARIABLES.md and wind_totals_test.py (both
  2026-12-20) report that recorded wind moves the final total under the
  closing total (r -0.078 on 2006-2015, -0.084 on 2016-2025), and the
  registered windy-under rule failed. No passing-yards error with wind has
  been computed in this repository. Nothing below was tuned.

  The features, from nfl/data/games.csv.gz by game_id:
    wind_mph      the recorded wind (mph) where roof is "outdoors" or
                  "open" and a wind is recorded; 0 under a dome or a closed
                  roof (no wind reaches the field)
    wind_strong   max(0, wind_mph - 10): strong wind may bite harder
    wind_unknown  1 where roof is "outdoors" or "open" (or not recorded)
                  and no wind is recorded, else 0 (wind_mph is then 0)
  Nothing else (no temperature, no roof flag): the question is wind.

  The baseline and the candidate. Baseline: nfl_props' shipped ridge for
  passing yards (MODEL["pass"], ridge_columns("pass")), refitted here; it
  must equal nfl_props.walk_forward's pass_ridge on every row to 1e-6, or
  nothing is scored. Candidate: the same columns plus the three above, the
  same learner (_RootRidge, alpha 10), the same walk-forward: season S
  fitted on 2013 to S - 1 (nfl_props.TRAIN_FROM; snap counts, which the
  props frame needs, start there - the proposal's "fitted on 2006-2015" is
  not possible, so the judged span is the same and each season's fit uses
  every earlier season from 2013).

  The rows. Starting quarterbacks (nfl_props.measured(frame, "pass")),
  labelled, kickoff before 2026-12-22T00:00Z. JUDGED: seasons 2016-2025.
  2014-2015 (the dev years, used below for the power estimate) and 2026
  are reported and never decide.

  The measure. Per QB-game d = |candidate - yards| - |baseline - yards|.
  Mean d, its standard error clustered by week (season and week: one
  week's weather systems span several games), with G/(G-1).

  The rule. PASS only if the 2016-2025 mean d has a two-sided 95% interval
  (z = 1.96, week-clustered) entirely below 0.

  Secondary, reported and never a reason to pass: each half (2016-2020,
  2021-2025) and 2026; both MAEs; the over-share of each; mean d by wind
  band (under a roof, outdoor 0-9, 10-14, 15-19, 20+ mph, unknown); the
  candidate's wind coefficients (on the standardised scale) in the
  2025-fitted model; wind coverage by season.

  Smallest detectable effect (G1-03: from --dry-run, which scores no
  judged row - its fits, like the walk-forward's, learn from the seasons
  before the one they project, but no judged row's own yards are read and
  no error on 2016-2026 is computed. The baseline's residuals on the dev years
  2014-2015 (1068 QB-games, out of sample) are resampled onto the 2016-2025
  rows' baseline projections, 200 times; d is scored against those
  simulated yards with the candidate's projections, and the week-clustered
  standard error averaged; 80% power at the two-sided z = 1.96):
    0.250 yards a QB-game (predicted SE 0.089), on 5522 judged rows in
    215 weeks.
  The kind "NFL passing yards MAE" has fewer than 3 past effects
  (scripts/registered/registry.json): no yardstick to compare with. A fail
  smaller than this is not evidence that wind does nothing.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into wind_pass_yards_test_plan.sha256 at
  registration, and main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in wind_pass_yards_test_plan.sha256 and main()
refuses to run if it moves.

  Run once, 2026-12-22 (plan sha256 e1e061fce1c0, registered
  15:39:01Z). Result in wind_pass_yards_test.json. The baseline reproduced
  nfl_props' pass_ridge exactly (largest gap 0.0).

  VERDICT: FAIL. On 2016-2025 (5522 QB-games, 215 weeks) the wind moved
  the absolute error by -0.180 yards a QB-game; the 95% interval, -0.360 to
  +0.0007, reaches 0. MAE 56.49 -> 56.31. Nothing ships, step 2 (a
  forecast store) is not started, and by the plan's rule the weather
  question for passing yards is closed.

  Reported, never a pass: the effect is smaller than the plan's smallest
  detectable effect (0.25 yards), so this fail is not evidence that wind
  does nothing - only that a whole-season effect this small cannot be
  confirmed on ten seasons. 2016-2020 alone cleared (-0.31, interval -0.56
  to -0.07); 2021-2025 did not (-0.05, -0.32 to +0.21); 2026 -0.10. The
  gain sat in strong wind: 15-19 mph -2.46 yards (322 QB-games), 20+ mph
  -3.57 (86); calm or roofed games moved by about +-0.1 and unknown-wind
  games +0.70 (348). Choosing a strong-wind-only rule now would be choosing
  after the result; at most it is a hypothesis for a new test. The dev
  years (2014-2015) were +0.22 (interval -0.37 to +0.81).

    python nfl/engine/experiments/wind_pass_yards_test.py [--dry-run]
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nfl_backtest as bt  # noqa: E402
import nfl_data as nd  # noqa: E402
import nfl_props as npr  # noqa: E402

PLAN_FILE = Path(__file__).with_name("wind_pass_yards_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
SPAN = (2014, 2026)
DEV = (2014, 2015)
JUDGED = (2016, 2025)
PARTS = {"2016-2020": (2016, 2020), "2021-2025": (2021, 2025), "2026": (2026, 2026)}
CUT = pd.Timestamp("2026-12-22T00:00:00Z")
Z = 1.959964
POWER_Z = 0.841621
OPEN_AIR = ("outdoors", "open")
WIND = ["wind_mph", "wind_strong", "wind_unknown"]
STRONG_FROM = 10.0
SIMS = 200
BANDS = (("under a roof", None), ("outdoor 0-9", (0, 10)), ("outdoor 10-14", (10, 15)),
         ("outdoor 15-19", (15, 20)), ("outdoor 20+", (20, math.inf)), ("unknown", None))
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES}


# ---------------------------------------------------------------- registration

def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in INPUTS.items()}


def check_plan(path=PLAN_FILE, register=False):
    """Refuse to run if the plan or the inputs moved since registration;
    `register` writes the registration (once, before any run)."""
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
              "note": "sha256 of wind_pass_yards_test plan_text() and of its input files, written "
                      "before the run; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the features

def wind_columns(games):
    """game_id -> wind_mph, wind_strong, wind_unknown (the plan's)."""
    # nfl_data.load_games() keeps no wind: the schedule file on disk has it.
    g = pd.read_csv(nd.GAMES, usecols=["game_id", "roof", "wind"], low_memory=False)
    g = g[g["game_id"].isin(set(games["game_id"]))].copy()
    open_air = g["roof"].isin(OPEN_AIR) | g["roof"].isna()
    known = open_air & g["wind"].notna()
    g["wind_mph"] = np.where(known, g["wind"].astype(float), 0.0)
    g["wind_strong"] = np.maximum(0.0, g["wind_mph"] - STRONG_FROM)
    g["wind_unknown"] = (open_air & ~known).astype(float)
    g["band"] = np.select(
        [~open_air, ~known, g["wind_mph"] < 10, g["wind_mph"] < 15, g["wind_mph"] < 20],
        ["under a roof", "unknown", "outdoor 0-9", "outdoor 10-14", "outdoor 15-19"], "outdoor 20+")
    return g.set_index("game_id")[WIND + ["band"]]


def frame_with_wind(games):
    pf = npr.build(games, npr.load_lines())
    w = wind_columns(games)
    joined = w.reindex(pf["game_id"].to_numpy())
    for c in WIND + ["band"]:
        pf[c] = joined[c].to_numpy()
    return pf


def projections(pf):
    """Walk-forward baseline and candidate projections of passing yards,
    and the coefficients of the last candidate fit."""
    base_cols = npr.ridge_columns("pass")
    cols = {"base": base_cols, "cand": base_cols + WIND}
    out = {k: pd.Series(np.nan, index=pf.index) for k in cols}
    coef = None
    for season in range(SPAN[0], SPAN[1] + 1):
        in_season = pf["season"] == season
        train = pf[pf["season"].between(npr.TRAIN_FROM, season - 1)]
        train = train[npr.labelled(train) & npr.trains_on(train, "pass")]
        test = in_season & npr.applies(pf, "pass")
        if not test.any() or not len(train):
            continue
        for name in cols:
            est = npr._RootRidge()
            with npr.threadpool_limits(1, user_api="openmp"):
                est.fit(npr._x(train, cols[name]), train[npr.YARDS["pass"]].to_numpy(float))
            out[name][test] = npr.PropModel("pass", "ridge", est, list(cols[name]), len(train)).predict(pf[test])
            if name == "cand" and season == JUDGED[1]:
                ridge = est.pipe.steps[-1][1]
                coef = {c: float(v) for c, v in zip(cols[name], ridge.coef_) if c in WIND}
    return out["base"], out["cand"], coef


def _week(pf):
    return pf["season"].astype(int).astype(str) + "-" + pf["week"].astype(int).astype(str)


def rows_of(pf, span, base, cand):
    kick = pd.to_datetime(pf["kickoff"], utc=True, errors="coerce")
    return (npr.labelled(pf) & npr.measured(pf, "pass") & pf["season"].between(*span) & (kick < CUT)
            & base.notna() & cand.notna()).to_numpy()


# ---------------------------------------------------------------- power (no judged outcome)

def dry_run(pf, base, cand, sims=SIMS, seed=0):
    """The smallest detectable effect from the dev years' residuals and the
    judged rows' projections alone: no judged row's yards are read."""
    dev = rows_of(pf, DEV, base, cand)
    resid = (pf[npr.YARDS["pass"]].to_numpy(float) - base.to_numpy(float))[dev]
    kick = pd.to_datetime(pf["kickoff"], utc=True, errors="coerce")
    judged = (npr.measured(pf, "pass") & pf["season"].between(*JUDGED) & (kick < CUT)
              & base.notna() & cand.notna()).to_numpy()
    b, c = base.to_numpy(float)[judged], cand.to_numpy(float)[judged]
    weeks = _week(pf).to_numpy()[judged]
    rng = np.random.default_rng(seed)
    ses = []
    for _ in range(sims):
        y = np.maximum(b + rng.choice(resid, size=len(b), replace=True), 0)
        ses.append(bt.paired_diff(np.abs(c - y) - np.abs(b - y), weeks)["se_game"])
    se = float(np.mean(ses))
    return {"dev_rows": int(dev.sum()), "judged_rows": int(judged.sum()), "weeks": int(len(set(weeks))),
            "predicted_se": se, "mde": (Z + POWER_Z) * se, "sims": sims}


# ---------------------------------------------------------------- the run

def judge(pf, base, cand):
    y = pf[npr.YARDS["pass"]].to_numpy(float)
    b, c = base.to_numpy(float), cand.to_numpy(float)
    weeks = _week(pf).to_numpy()

    def part(span):
        sel = rows_of(pf, span, base, cand)
        if not sel.any():
            return {"rows": 0}
        d = np.abs(c[sel] - y[sel]) - np.abs(b[sel] - y[sel])
        r = bt.paired_diff(d, weeks[sel])
        se = r["se_game"]
        r.update(lo=None if se is None else r["diff"] - Z * se, hi=None if se is None else r["diff"] + Z * se,
                 mae={"base": float(np.abs(b[sel] - y[sel]).mean()), "candidate": float(np.abs(c[sel] - y[sel]).mean())},
                 over={"base": float((y[sel] > b[sel]).mean()), "candidate": float((y[sel] > c[sel]).mean())})
        r["weeks"] = r.pop("games")
        return r

    judged = part(JUDGED)
    sel = rows_of(pf, JUDGED, base, cand)
    bands = {}
    for name, _ in BANDS:
        m = sel & (pf["band"] == name).to_numpy()
        bands[name] = ({"rows": int(m.sum()), "diff": float((np.abs(c[m] - y[m]) - np.abs(b[m] - y[m])).mean())}
                       if m.any() else {"rows": 0, "diff": None, "why": "no judged rows in this band"})
    return {"judged": judged, "parts": {k: part(v) for k, v in PARTS.items()}, "dev": part(DEV), "bands": bands,
            "pass": bool(judged.get("hi") is not None and judged["hi"] < 0)}


def coverage(pf):
    sel = npr.measured(pf, "pass") & pf["season"].between(*SPAN)
    out = {}
    for s, g in pf[sel].groupby("season"):
        open_air = g["band"] != "under a roof"
        out[int(s)] = {"qb_games": int(len(g)), "open_air": int(open_air.sum()),
                       "wind_recorded_open_air": float((open_air & (g["band"] != "unknown")).sum() / max(open_air.sum(), 1))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power estimate only; reads no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    t0 = time.time()
    games = nd.load_games()
    pf = frame_with_wind(games)
    base, cand, coef = projections(pf)
    if a.dry_run:
        print(json.dumps(dry_run(pf, base, cand), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    shipped = npr.walk_forward(pf, start=SPAN[0], end=SPAN[1], kinds=("ridge",), stats=("pass",))["pass_ridge"]
    both = shipped.notna() | base.notna()
    gap = float(np.nanmax(np.abs((base - shipped)[both].to_numpy(float))))
    ok = bool((shipped.notna() == base.notna()).all() and gap <= 1e-6)
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
              "features": WIND, "checks": {"baseline": {"ok": ok, "max_abs_gap": gap}}}
    if ok:
        result.update(judge(pf, base, cand), coefficients_2025_fit=coef, coverage=coverage(pf))
        result["verdict"] = "PASS" if result["pass"] else "FAIL"
    else:
        result.update(scored=False, verdict="NOT SCORED: the baseline does not reproduce nfl_props")
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"])


if __name__ == "__main__":
    main()
