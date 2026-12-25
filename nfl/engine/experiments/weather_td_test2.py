"""Game-day weather in the touchdown model: with the day-ahead forecast
added, does the model say better who scores? One pre-registered test, run
once.

PRE-REGISTERED PLAN - written 2026-12-25, before this file computed any
log loss of any touchdown chance that reads weather.

  The second registration. experiments/weather_td_test.py, the same test,
  ran once (2026-12-25T05:21Z) and was NOT SCORED: its refitted baseline
  differed from nfl_td's chances by up to 1.9e-5 (allowed: 1e-6) - the
  same rows in a different memory order - and its check stopped it before
  any log loss was computed, so no outcome was read. This file is that
  test with one change: the baseline is nfl_td.fit itself on the same
  frame slices nfl_td.walk_forward uses, and the candidate's columns are
  read from the frame the same way.

  Why. The owner, 2026-12-25: in bad weather the ball is hard to catch, so
  touchdowns - receivers' above all - are less likely; lower them. The
  touchdown model (nfl_td, logistic on nfl_td.FEATURES) reads the team's
  implied points - the market's total and spread where posted, which
  already price the weather - but nothing that says the weather is bad,
  so it cannot move scoring from receivers to runners.

  What was seen before. experiments/weather_test.py (run 2026-12-25, FAIL
  in all three arms): the forecast in the model's game total, receiving
  and rushing yards. Its total arm went the expected way (-0.09 points a
  game, -1.2 in wind of 15+ mph) without clearing its rule; receiving yards
  -0.009 yards; rushing nothing. Nothing has measured weather in the
  touchdown model.

  The weather. nfl_weather.inputs, as weather_test.py: wind, wind_strong,
  rain, cold over the game window, 0 under a roof; FITS read the
  reanalysis, JUDGED rows the forecast issued a day before. Two more, so
  that receivers can lose more than runners:
    rec_wind  wind x receiver      receiver: position WR or TE
    rec_rain  rain x receiver
  A judged open-air row without a day-ahead forecast is not judged
  (counted); a training open-air row without reanalysis enters at 0
  (counted).

  The baseline and the candidate. Baseline: nfl_td's shipped learner
  (StandardScaler + logistic, C = nfl_td.LOGISTIC_C) on nfl_td.FEATURES,
  refitted here; it must equal nfl_td.walk_forward's "logistic" column on
  every judged row to 1e-6, or nothing is scored. Candidate: the same
  learner on the same rows with the six weather columns added. Season S is
  fitted on nfl_td's labelled rows of nfl_td.TRAIN_FROM (2013) to S - 1.

  The rows. nfl_td's rows (one per player-game), labelled, seasons 2024,
  2025 and 2026, kicked off before 2026-12-25T00:00Z.

  The measure. Per row, the candidate's log loss minus the baseline's; its
  mean; its standard error clustered by week (season and week: a week's
  weather systems span several games), with G/(G-1).

  The rule. PASS only if the mean's two-sided 95% interval (z = 1.96) lies
  entirely below 0.

  What ships. By the owner's instruction the touchdown chances read the
  weather whatever the verdict, labelled with it (as the game total, by
  the owner's choice after weather_test.py). A PASS lets the label say the
  weather was measured to help; a FAIL says it did not clear its test.
  One exception: if the interval lies entirely ABOVE 0 - the weather
  measured to make the chances worse - nothing ships and the owner is
  told.

  Secondary, reported and never a reason to pass: each season; by
  position (QB, RB, WR, TE); the rows in rough weather (open air and wind
  15+ mph, rain 1 mm+ or 32F or below) and in calm weather - the mean
  chance each projection gave and the share that scored, for receivers
  (WR, TE) and for the rest; the upper bound - the judged rows with the
  reanalysis in place of the forecast; the candidate's weather
  coefficients (standardised scale) in the 2026 fit.

  Smallest detectable effect (from --dry-run, which reads no judged
  outcome: each judged row's outcome is drawn 200 times from the
  baseline's own chance, d is scored on those draws with both projections,
  and the week-clustered standard error averaged; 80% power at the
  two-sided z = 1.96):
    0.00040 nats a player-game (predicted SE 0.00014), on 19,296 judged
    rows in 59 weeks. The registry's yardstick for "NFL touchdown log
    loss" (scripts/registered/registry.json) is 0.00033: this test cannot
    quite see an effect that size.
  A fail smaller than this is not evidence that the weather does nothing.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into weather_td_test2_plan.sha256 at registration,
  and main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in weather_td_test2_plan.sha256 and main() refuses to
run if it moves.

    python nfl/engine/experiments/weather_td_test2.py --dry-run
    python nfl/engine/experiments/weather_td_test2.py --register
    python nfl/engine/experiments/weather_td_test2.py
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nfl_backtest as bt  # noqa: E402
import nfl_data as nd  # noqa: E402
import nfl_model as nm  # noqa: E402
import nfl_td as td  # noqa: E402
import nfl_weather as nw  # noqa: E402

PLAN_FILE = Path(__file__).with_name("weather_td_test2_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
JUDGED = (2024, 2026)
CUT = pd.Timestamp("2026-12-25T00:00:00")
Z = 1.959964
POWER_Z = 0.841621
SIMS = 200
RECEIVERS = ("WR", "TE")
WX = nw.INPUTS + ["rec_wind", "rec_rain"]
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "weather": nw.WEATHER}


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in INPUTS.items()}


def check_plan(path=PLAN_FILE, register=False):
    current, inputs = plan_sha256(), input_hashes()
    if "MDE_LINES" in plan_text():
        raise SystemExit("the plan has no smallest detectable effect yet: run --dry-run and write it in")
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
              "note": "sha256 of weather_td_test2 plan_text() and of its input files, written before the run; "
                      "main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def weather_columns(frame, roofed, store, kind):
    """WX for td rows from `store` rows of `kind` (NaN where open air and none)."""
    w = nw.inputs(frame["game_id"], roofed, store, kind)
    rec = frame["position"].isin(RECEIVERS).to_numpy(float)
    w["rec_wind"] = w["wind"].to_numpy(float) * rec
    w["rec_rain"] = w["rain"].to_numpy(float) * rec
    return w[WX].to_numpy(float)


def _learner():
    return make_pipeline(StandardScaler(), LogisticRegression(C=td.LOGISTIC_C, max_iter=3000))


def project(f, roofed, store):
    """base, cand (forecast), cand_re (reanalysis) chances for JUDGED seasons,
    the 2026 fit's weather coefficients, training rows without reanalysis.
    The baseline is nfl_td.fit itself; the candidate is fitted and read on
    frame slices taken the same way (nfl_td._x of a sliced frame)."""
    w_fit = weather_columns(f, roofed, store, "reanalysis")
    w_judge = {"cand": weather_columns(f, roofed, store, "forecast_day1"), "cand_re": w_fit}
    fit_frame = f.assign(**{c: np.nan_to_num(w_fit[:, i], nan=0.0) for i, c in enumerate(WX)})
    out = {k: np.full(len(f), np.nan) for k in ("base", "cand", "cand_re")}
    ok = td.labelled(f)
    coef, no_re = None, {}
    cols = td.FEATURES + WX
    for season in range(JUDGED[0], JUDGED[1] + 1):
        test = (f["season"] == season)
        train_mask = ok & f["season"].between(td.TRAIN_FROM, season - 1)
        if not test.any() or not train_mask.any():
            continue
        out["base"][test.to_numpy()] = td.fit(f[train_mask], "logistic").predict(f[test])
        tm = train_mask.to_numpy()
        no_re[season] = int((~roofed[tm] & ~np.isfinite(w_fit[tm]).all(axis=1)).sum())
        train = fit_frame[train_mask]
        cand = _learner().fit(td._x(train, cols), train["scored"].astype(int).to_numpy())
        for key, wj in w_judge.items():
            rows = f[test].assign(**{c: np.nan_to_num(wj[test.to_numpy(), i], nan=0.0) for i, c in enumerate(WX)})
            p = cand.predict_proba(td._x(rows, cols))[:, 1]
            p[~np.isfinite(wj[test.to_numpy()]).all(axis=1)] = np.nan
            out[key][test.to_numpy()] = p
        if season == JUDGED[1]:
            coef = {c: float(v) for c, v in zip(cols, cand.steps[-1][1].coef_[0]) if c in WX}
    return out, coef, no_re


def frames():
    games = nd.load_games()
    f, _ = td.build_with_state(games, td.load_lines())
    feat = nm.feature_frame()
    roof = feat.set_index("game_id")["roof_class"]
    roofed = f["game_id"].map(roof).isin(nw.ROOFED).to_numpy()
    return f, roofed, nw.load()


def kick(f):
    return pd.to_datetime(f["kickoff"], utc=True, errors="coerce").dt.tz_localize(None)


def judged_rows(f, out, key="cand"):
    return (td.labelled(f) & f["season"].between(*JUDGED) & (kick(f) < CUT)).to_numpy() \
        & np.isfinite(out["base"]) & np.isfinite(out[key])


def weeks(f):
    return f["season"].astype(int).astype(str).to_numpy() + "-" + f["week"].astype(int).astype(str).to_numpy()


def logloss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def score(f, out, sel, key="cand"):
    if not sel.any():
        return {"rows": 0}
    y = f["scored"].astype(float).to_numpy()[sel]
    b, c = out["base"][sel], out[key][sel]
    d = logloss(c, y) - logloss(b, y)
    r = bt.paired_diff(d, weeks(f)[sel])
    se = r["se_game"]
    r.update(lo=None if se is None else r["diff"] - Z * se, hi=None if se is None else r["diff"] + Z * se,
             log_loss={"base": float(logloss(b, y).mean()), "candidate": float(logloss(c, y).mean())},
             said={"base": float(b.mean()), "candidate": float(c.mean())}, scored=float(y.mean()))
    r["weeks"] = r.pop("games")
    return r


def rough_mask(f, roofed, store):
    w = nw.inputs(f["game_id"], roofed, store, "forecast_day1")
    wind, rain, cold = (w[k].to_numpy(float) for k in ("wind", "rain", "cold"))
    open_ = ~roofed & np.isfinite(wind)
    return open_ & ((wind >= 15) | (rain >= 1) | (cold >= 8)), open_


def dry_run(f, out, sims=SIMS, seed=0):
    sel = (f["season"].between(*JUDGED) & (kick(f) < CUT)).to_numpy() \
        & np.isfinite(out["base"]) & np.isfinite(out["cand"]) & td.labelled(f).to_numpy()
    b, c, wk = out["base"][sel], out["cand"][sel], weeks(f)[sel]
    rng = np.random.default_rng(seed)
    ses = []
    for _ in range(sims):
        y = (rng.random(len(b)) < b).astype(float)
        ses.append(bt.paired_diff(logloss(c, y) - logloss(b, y), wk)["se_game"])
    se = float(np.mean(ses))
    return {"judged_rows": int(sel.sum()), "weeks": int(len(set(wk))), "predicted_se": se,
            "mde": (Z + POWER_Z) * se, "sims": sims}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    t0 = time.time()
    if not a.dry_run:
        stored = check_plan()
        if OUT.exists():
            raise SystemExit(f"{OUT.name} exists: this test runs once")
    f, roofed, store = frames()
    out, coef, no_re = project(f, roofed, store)
    if a.dry_run:
        print(json.dumps(dry_run(f, out), indent=1))
        return
    shipped = td.walk_forward(f, start=JUDGED[0], end=JUDGED[1], kinds=("logistic",))["logistic"].to_numpy(float)
    sel = judged_rows(f, out)
    gap = float(np.nanmax(np.abs(out["base"][sel] - shipped[sel])))
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
              "weather_columns": WX, "checks": {"baseline": {"ok": gap <= 1e-6, "max_abs_gap": gap}}}
    if gap <= 1e-6:
        judged = score(f, out, sel)
        rough, open_ = rough_mask(f, roofed, store)
        rec = f["position"].isin(RECEIVERS).to_numpy()
        result.update(
            judged=judged, passed=bool(judged.get("hi") is not None and judged["hi"] < 0),
            by_season={str(s): score(f, out, sel & (f["season"] == s).to_numpy()) for s in range(JUDGED[0], JUDGED[1] + 1)},
            by_position={p: score(f, out, sel & (f["position"] == p).to_numpy()) for p in ("QB", "RB", "WR", "TE")},
            weather={"rough receivers": score(f, out, sel & rough & rec), "rough the rest": score(f, out, sel & rough & ~rec),
                     "calm open air receivers": score(f, out, sel & open_ & ~rough & rec),
                     "calm open air the rest": score(f, out, sel & open_ & ~rough & ~rec)},
            upper_bound=score(f, out, judged_rows(f, out, "cand_re"), "cand_re"),
            coefficients_2026_fit=coef, training_open_air_without_reanalysis=no_re,
            coverage={"eligible_open_air": int(((td.labelled(f) & f["season"].between(*JUDGED)
                                                 & (kick(f) < CUT)).to_numpy() & ~roofed).sum()),
                      "judged_open_air": int((sel & ~roofed).sum()), "judged_rows": int(sel.sum())})
        result["verdict"] = "PASS" if result["passed"] else "FAIL"
    else:
        result.update(verdict="NOT SCORED: the baseline does not reproduce nfl_td")
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"])


if __name__ == "__main__":
    main()
