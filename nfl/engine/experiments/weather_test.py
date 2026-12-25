"""Game-day weather in the NFL models: does the day-ahead forecast make the
model's game total, and its receiving and rushing yards, closer to what
happened? One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-25, before this file computed any
error of any projection that reads weather.

  Why. The owner, 2026-12-25: the model's total and its players' yards do
  not know the weather - rain and wind make the ball hard to throw and
  catch, so points and receiving yards fall and teams run. The model's
  total (nfl_model.fit_total) reads no weather; the market's total does.

  What was seen before. wind_totals_test.py (2026-12-20, FAIL): betting the
  under in windy games did not beat the closing total. wind_pass_yards_test
  .py (2026-12-22, FAIL): adding the recorded wind to the passing-yards
  projection did not clear its rule (2016-2025 mean change -0.18 yards,
  interval -0.36 to +0.001); its bands were -2.5 yards at 15-19 mph and
  -3.6 at 20+. That plan closed the weather question for PASSING yards, so
  passing yards are not tested here. Nothing has measured weather in the
  model's game total, nor in receiving or rushing yards, and nothing has
  measured precipitation or a forecast at all. VARIABLES.md reports the
  recorded wind's correlation with (final total - closing total), -0.08.

  The weather (nfl_weather.py, Open-Meteo, free). Per game, over the game
  window (the kickoff's hour and the two after, UTC): the mean wind at 10 m
  (mph), the total precipitation (mm) and the mean temperature (F), at the
  stadium's coordinates (nfl_weather.VENUES). The inputs (nfl_weather
  .inputs): wind; wind_strong = max(0, wind - 10); rain = precipitation
  capped at 10 mm; cold = max(0, 40 - temperature). All four are 0 for a
  game under a roof (roof class dome or retractable, as the total model's
  own dome input). Two kinds:
    reanalysis     ERA5, what the weather was: every FIT reads these
    forecast_day1  the forecast issued about a day before each hour (on file
                   from the 2024 season): every JUDGED projection reads
                   these. The live app reads a forecast hours before
                   kickoff, so judging on a day-old one is the harder test.
  A judged open-air game without a day-ahead forecast is not judged (both
  projections dropped; counted). A training open-air game without
  reanalysis enters with zero inputs (counted).

  The three arms. Each: the shipped learner, and the same learner with the
  four inputs added - same rows, same fit, same walk-forward (season S
  fitted on every earlier season from the model's own first training
  season).
    total  nfl_model's total: ridge (alpha 10, standardised) on
           nfl_features.TOTAL_FEATURES, fitted on played games from
           nfl_backtest.TRAIN_FROM (2002) to S - 1. The baseline must equal
           nfl_model.walk_forward's total_pred on every judged row to 1e-9.
    rec    nfl_props' receiving-yards ridge (_RootRidge on
           ridge_columns("rec")), its rows and positions, from
           nfl_props.TRAIN_FROM (2013). Measured on nfl_props.measured(,
           "rec"). The baseline must equal nfl_props.walk_forward's rec_ridge
           to 1e-6.
    rush   the same for rushing yards ("rush").

  The rows. JUDGED: seasons 2024, 2025 and 2026, kicked off before
  2026-12-25T00:00Z, with the outcome on file (the game's total points; a
  player's labelled yards). Nothing else decides.

  The measure. Per row d = |candidate - outcome| - |baseline - outcome|; its
  mean; its standard error clustered by week (season and week: one week's
  weather systems span several games), with G/(G-1)
  (nfl_backtest.paired_diff).

  The rule. Three arms, so each is judged at a family-wise 95%: an arm
  PASSES only if its two-sided 98.33% interval (z = 2.3940) of the mean d
  lies entirely below 0. Each arm ships on its own verdict:
    total PASS  the model's total (and the predicted score built from it,
                and the side the model's total agrees with on the bet
                board) reads the weather: fitted on reanalysis, live on the
                latest forecast for the stadium
    rec / rush PASS  that projection reads the weather the same way
  A FAIL ships nothing of that arm. Either way the forecast itself is shown
  on each game as information, labelled with what reads it.

  Secondary, reported and never a reason to pass: each season; open-air
  rows only; mean d by forecast band (under a roof; open air calm and dry -
  wind under 15 mph, under 1 mm, above 32F; wind 15+ mph; rain 1 mm+;
  freezing, 32F or below - the last three overlap); the upper bound - the
  same judged rows and 2016-2023 with the reanalysis in place of the
  forecast; for the total, the side of the closing total each projection
  agrees with and how often that side won (pushes and ties no bet); the
  candidates' weather coefficients (standardised scale) in the 2026 fits;
  the forecast and reanalysis coverage.

  Smallest detectable effect (from --dry-run, which scores no judged row:
  its fits, like the walk-forward's, learn from the seasons before the one
  they project, but no judged row's own outcome is read and no error on a
  judged row is computed. The baseline's out-of-sample residuals on
  2016-2023 are resampled onto the judged rows' baseline projections, 200
  times; d is scored against those simulated outcomes with the candidate's
  projections, and the week-clustered standard error averaged; 80% power at
  the two-sided z = 2.3940):
    total  0.150 points a game (predicted SE 0.046), on 794 judged games in
           59 weeks. Its kind (the game total's MAE) has no past effects in
           scripts/registered/registry.json: no yardstick to compare with.
    rec    0.022 yards a player-game (predicted SE 0.0069), on 11,806 judged
           rows in 59 weeks. The registry's yardstick for "NFL receiving
           yards MAE" is 0.0098: this arm cannot see an effect that size.
    rush   0.0049 yards a player-game (predicted SE 0.0015), on 5,720 judged
           rows in 59 weeks. The yardstick for "NFL rushing yards MAE" is
           0.021: this arm can.
  A fail smaller than its arm's figure is not evidence that the weather
  does nothing.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into weather_test_plan.sha256 at registration, and
  main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in weather_test_plan.sha256 and main() refuses to run
if it moves.

  Run once, 2026-12-25 (registered 04:59:59Z). Result in weather_test.json.
  Every baseline reproduced the shipped model (largest gap 1e-10).

  VERDICT: FAIL in all three arms.
    total  -0.091 points a game (MAE 10.39 -> 10.30), interval -0.214 to
           +0.032, on 794 games. 2024 +0.05, 2025 -0.16, 2026 -0.17. In the
           bands: wind 15+ mph -1.15 (26 games), rain 1 mm+ -0.39 (47),
           freezing -0.41 (52), calm and dry -0.09, under a roof +0.01. The
           upper bound with the actual weather: -0.114 on the same games;
           -0.101 (-0.180 to -0.023) on 2016-2023, which clears. The side of
           the closing total: 409 of 791 without weather, 411 with.
           Coefficients (standardised): wind -1.35, strong wind -0.22, rain
           -0.73, cold -0.28. The observed effect is below the plan's
           smallest detectable one (0.150): not evidence of no effect.
    rec    -0.009 yards (-0.026 to +0.009); wind 15+ -0.28.
    rush   +0.001 yards (-0.002 to +0.004): nothing.

  THE OWNER'S CHOICE, 2026-12-25, after this result: the model's game
  total, the predicted score built from it and the bet board's side of the
  total read the weather anyway - the candidate's rule (fitted on the
  reanalysis, live on the latest forecast; a game in the open without a
  forecast keeps the total without weather) - labelled on every card as not
  having cleared this test, its live record kept. The total that other
  models read (nfl_first_td's input, total_pred) is unchanged. Receiving
  and rushing yards do not read the weather.

    python nfl/engine/experiments/weather_test.py --dry-run
    python nfl/engine/experiments/weather_test.py --register
    python nfl/engine/experiments/weather_test.py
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
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nfl_backtest as bt  # noqa: E402
import nfl_data as nd  # noqa: E402
import nfl_features as nf  # noqa: E402
import nfl_model as nm  # noqa: E402
import nfl_props as npr  # noqa: E402
import nfl_weather as nw  # noqa: E402

PLAN_FILE = Path(__file__).with_name("weather_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
JUDGED = (2024, 2026)
POWER_SPAN = (2016, 2023)
SPAN = (2016, 2026)
CUT = pd.Timestamp("2026-12-25T00:00:00")           # naive UTC, as the frames' kickoffs
Z = 2.393980                                         # two-sided, 0.05 / 3 arms
POWER_Z = 0.841621
SIMS = 200
ARMS = ("total", "rec", "rush")
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES, "weather": nw.WEATHER}


# ---------------------------------------------------------------- registration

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
              "note": "sha256 of weather_test plan_text() and of its input files, written before the run; "
                      "main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the weather

def weather_of(game_ids, roofed, store):
    """{kind: inputs frame aligned to game_ids} for the fit and judge kinds."""
    return {k: nw.inputs(game_ids, roofed, store, k) for k in ("reanalysis", "forecast_day1")}


def bands(w, roofed):
    """Boolean masks of the plan's forecast bands (the last three overlap)."""
    wind = w["wind"].to_numpy(float)
    rain = w["rain"].to_numpy(float)
    cold = w["cold"].to_numpy(float)          # 40 - temp: freezing (32F or below) is cold >= 8
    open_ = ~np.asarray(roofed, bool) & np.isfinite(wind)
    return {"under a roof": np.asarray(roofed, bool),
            "open air calm and dry": open_ & (wind < 15) & (rain < 1) & (cold < 8),
            "wind 15+ mph": open_ & (wind >= 15), "rain 1 mm+": open_ & (rain >= 1),
            "freezing (32F or below)": open_ & (cold >= 8)}


# ---------------------------------------------------------------- the arms

def _ridge_total():
    return make_pipeline(StandardScaler(), Ridge(alpha=nm.RIDGE_ALPHA))


def total_arm():
    """frame-level: base, cand (forecast), cand_re (reanalysis) total
    projections for SPAN, the 2026 fit's weather coefficients and coverage."""
    frame = nm.feature_frame()
    store = nw.load()
    roofed = nw.roofed_of(frame)
    w = weather_of(frame["game_id"], roofed, store)
    base_x = nm._x(frame, nf.TOTAL_FEATURES)
    fit_w = w["reanalysis"][nw.INPUTS].to_numpy(float)
    out = {k: np.full(len(frame), np.nan) for k in ("base", "cand", "cand_re")}
    coef, no_re = None, {}
    for season in range(SPAN[0], SPAN[1] + 1):
        test = (frame["season"] == season).to_numpy()
        train = (frame["played"] & frame["season"].between(bt.TRAIN_FROM, season - 1)).to_numpy()
        if not test.any():
            continue
        y = frame.loc[train, "total"].to_numpy(float)
        base = _ridge_total().fit(base_x[train], y)
        out["base"][test] = base.predict(base_x[test])
        xw = np.nan_to_num(fit_w[train], nan=0.0)
        no_re[season] = int((~roofed[train] & ~np.isfinite(fit_w[train]).all(axis=1)).sum())
        cand = _ridge_total().fit(np.column_stack([base_x[train], xw]), y)
        for key, kind in (("cand", "forecast_day1"), ("cand_re", "reanalysis")):
            wt = w[kind][nw.INPUTS].to_numpy(float)[test]
            pred = cand.predict(np.column_stack([base_x[test], np.nan_to_num(wt, nan=0.0)]))
            pred[~np.isfinite(wt).all(axis=1)] = np.nan          # no weather of this kind: not projected
            out[key][test] = pred
        if season == SPAN[1]:
            ridge = cand.steps[-1][1]
            coef = {c: float(v) for c, v in zip(nf.TOTAL_FEATURES + nw.INPUTS, ridge.coef_) if c in nw.INPUTS}
    rows = pd.DataFrame({"season": frame["season"].to_numpy(), "week": frame["week"].to_numpy(),
                         "kickoff": pd.to_datetime(frame["kickoff"]).to_numpy(),
                         "y": frame["total"].to_numpy(float), "line": frame["total_line"].to_numpy(float),
                         "ok": (frame["played"] & frame["total"].notna()).to_numpy(), "roofed": roofed})
    for k, v in out.items():
        rows[k] = v
    return rows, w, coef, no_re, frame


def props_arm(stat, pf, roofed, w):
    """Player-level base, cand, cand_re projections of `stat` for SPAN."""
    base_cols = npr.ridge_columns(stat)
    fit_w = w["reanalysis"][nw.INPUTS].to_numpy(float)
    out = {k: np.full(len(pf), np.nan) for k in ("base", "cand", "cand_re")}
    coef, no_re = None, {}
    for season in range(SPAN[0], SPAN[1] + 1):
        in_season = (pf["season"] == season).to_numpy()
        tr = (pf["season"].between(npr.TRAIN_FROM, season - 1) & npr.labelled(pf) & npr.trains_on(pf, stat)).to_numpy()
        test = in_season & npr.applies(pf, stat).to_numpy()
        if not test.any() or not tr.any():
            continue
        y = pf.loc[tr, npr.YARDS[stat]].to_numpy(float)
        xb = npr._x(pf, base_cols)
        with npr.threadpool_limits(1, user_api="openmp"):
            base = npr._RootRidge().fit(xb[tr], y)
            out["base"][test] = np.clip(base.predict(xb[test]), 0.0, None)
            no_re[season] = int((~roofed[tr] & ~np.isfinite(fit_w[tr]).all(axis=1)).sum())
            cand = npr._RootRidge().fit(np.column_stack([xb[tr], np.nan_to_num(fit_w[tr], nan=0.0)]), y)
            for key, kind in (("cand", "forecast_day1"), ("cand_re", "reanalysis")):
                wt = w[kind][nw.INPUTS].to_numpy(float)[test]
                pred = np.clip(cand.predict(np.column_stack([xb[test], np.nan_to_num(wt, nan=0.0)])), 0.0, None)
                pred[~np.isfinite(wt).all(axis=1)] = np.nan
                out[key][test] = pred
        if season == SPAN[1]:
            ridge = cand.pipe.steps[-1][1]
            coef = {c: float(v) for c, v in zip(base_cols + nw.INPUTS, ridge.coef_) if c in nw.INPUTS}
    rows = pd.DataFrame({"season": pf["season"].to_numpy(), "week": pf["week"].to_numpy(),
                         "kickoff": pd.to_datetime(pf["kickoff"], utc=True, errors="coerce").dt.tz_localize(None).to_numpy(),
                         "y": pf[npr.YARDS[stat]].to_numpy(float),
                         "ok": (npr.labelled(pf) & npr.measured(pf, stat)).to_numpy(), "roofed": roofed})
    for k, v in out.items():
        rows[k] = v
    return rows, coef, no_re


def props_frame(frame):
    games = nd.load_games()
    pf = npr.build(games, npr.load_lines())
    roof = frame.set_index("game_id")["roof_class"]
    roofed = pf["game_id"].map(roof).isin(nw.ROOFED).to_numpy()
    w = weather_of(pf["game_id"], roofed, nw.load())
    return pf, roofed, w


# ---------------------------------------------------------------- judging

def _weeks(rows):
    return rows["season"].astype(int).astype(str).to_numpy() + "-" + rows["week"].astype(int).astype(str).to_numpy()


def selected(rows, span, key="cand"):
    return (rows["ok"] & rows["season"].between(*span) & (rows["kickoff"] < CUT)
            & rows["base"].notna() & rows[key].notna()).to_numpy()


def score(rows, sel, key="cand"):
    if not sel.any():
        return {"rows": 0}
    y, b, c = (rows[k].to_numpy(float)[sel] for k in ("y", "base", key))
    d = np.abs(c - y) - np.abs(b - y)
    r = bt.paired_diff(d, _weeks(rows)[sel])
    se = r["se_game"]
    r.update(lo=None if se is None else r["diff"] - Z * se, hi=None if se is None else r["diff"] + Z * se,
             mae={"base": float(np.abs(b - y).mean()), "candidate": float(np.abs(c - y).mean())})
    r["weeks"] = r.pop("games")
    return r


def lean(rows, sel, key):
    """The side of the closing total `key` agrees with, and how often it won."""
    y, line, p = (rows[k].to_numpy(float)[sel] for k in ("y", "line", key))
    ok = np.isfinite(line) & (p != line) & (y != line)
    won = (np.sign(p - line) == np.sign(y - line))[ok]
    return {"bets": int(ok.sum()), "won": int(won.sum()), "rate": float(won.mean()) if ok.any() else None}


def judge(rows, w_judge):
    sel = selected(rows, JUDGED)
    out = {"judged": score(rows, sel)}
    out["pass"] = bool(out["judged"].get("hi") is not None and out["judged"]["hi"] < 0)
    out["by_season"] = {str(s): score(rows, sel & (rows["season"] == s).to_numpy()) for s in range(JUDGED[0], JUDGED[1] + 1)}
    out["open_air"] = score(rows, sel & ~rows["roofed"].to_numpy())
    bmask = bands(w_judge, rows["roofed"].to_numpy())
    out["bands"] = {}
    for name, m in bmask.items():
        s = score(rows, sel & m)
        out["bands"][name] = {"rows": s["rows"], "diff": s.get("diff"),
                              "mae": s.get("mae")} if s["rows"] else {"rows": 0, "why": "no judged rows in this band"}
    out["upper_bound"] = {"judged_reanalysis": score(rows, selected(rows, JUDGED, "cand_re"), "cand_re"),
                          "2016-2023_reanalysis": score(rows, selected(rows, POWER_SPAN, "cand_re"), "cand_re")}
    open_judged = (rows["ok"] & rows["season"].between(*JUDGED) & (rows["kickoff"] < CUT) & ~rows["roofed"]).to_numpy()
    out["coverage"] = {"judged_open_air": int(open_judged.sum()),
                       "judged_open_air_with_forecast": int((open_judged & rows["cand"].notna().to_numpy()).sum())}
    return out


def dry_run_arm(rows, sims=SIMS, seed=0):
    dev = selected(rows, POWER_SPAN, "base")
    resid = (rows["y"].to_numpy(float) - rows["base"].to_numpy(float))[dev]
    judged = (rows["season"].between(*JUDGED) & (rows["kickoff"] < CUT) & rows["base"].notna()
              & rows["cand"].notna() & rows["ok"]).to_numpy()
    b, c = rows["base"].to_numpy(float)[judged], rows["cand"].to_numpy(float)[judged]
    weeks = _weeks(rows)[judged]
    rng = np.random.default_rng(seed)
    ses = []
    for _ in range(sims):
        y = np.maximum(b + rng.choice(resid, size=len(b), replace=True), 0)
        ses.append(bt.paired_diff(np.abs(c - y) - np.abs(b - y), weeks)["se_game"])
    se = float(np.mean(ses))
    return {"dev_rows": int(dev.sum()), "judged_rows": int(judged.sum()), "weeks": int(len(set(weeks))),
            "predicted_se": se, "mde": (Z + POWER_Z) * se, "sims": sims}


def all_arms(log=print):
    t0 = time.time()
    rows_t, w_t, coef_t, nore_t, frame = total_arm()
    log(f"   total arm projected ({time.time() - t0:.0f}s)")
    pf, roofed_p, w_p = props_frame(frame)
    arms = {"total": (rows_t, w_t["forecast_day1"], coef_t, nore_t)}
    for stat in ("rec", "rush"):
        r, c, n = props_arm(stat, pf, roofed_p, w_p)
        arms[stat] = (r, w_p["forecast_day1"], c, n)
        log(f"   {stat} arm projected ({time.time() - t0:.0f}s)")
    return arms, frame, pf


def baseline_checks(arms, frame, pf):
    checks = {}
    shipped = nm.walk_forward(frame)["total_pred"].astype(float).to_numpy()
    r = arms["total"][0]
    sel = selected(r, JUDGED)
    gap = float(np.nanmax(np.abs(r["base"].to_numpy(float)[sel] - shipped[sel]))) if sel.any() else None
    checks["total"] = {"ok": gap is not None and gap <= 1e-9, "max_abs_gap": gap}
    for stat in ("rec", "rush"):
        s = npr.walk_forward(pf, start=SPAN[0], end=SPAN[1], kinds=("ridge",), stats=(stat,))[f"{stat}_ridge"].to_numpy(float)
        r = arms[stat][0]
        sel = selected(r, JUDGED)
        gap = float(np.nanmax(np.abs(r["base"].to_numpy(float)[sel] - s[sel]))) if sel.any() else None
        checks[stat] = {"ok": gap is not None and gap <= 1e-6, "max_abs_gap": gap}
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power estimate only; reads no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    t0 = time.time()
    if not a.dry_run:
        stored = check_plan()
        if OUT.exists():
            raise SystemExit(f"{OUT.name} exists: this test runs once")
    arms, frame, pf = all_arms()
    if a.dry_run:
        print(json.dumps({k: dry_run_arm(v[0]) for k, v in arms.items()}, indent=1))
        return
    checks = baseline_checks(arms, frame, pf)
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
              "inputs_used": nw.INPUTS, "checks": checks, "arms": {}}
    for name, (rows, w_judge, coef, no_re) in arms.items():
        if not checks[name]["ok"]:
            result["arms"][name] = {"verdict": "NOT SCORED: the baseline does not reproduce the shipped model"}
            continue
        r = judge(rows, w_judge)
        if name == "total":
            sel = selected(rows, JUDGED)
            r["lean"] = {"baseline": lean(rows, sel, "base"), "candidate": lean(rows, sel, "cand")}
        r.update(coefficients_2026_fit=coef, training_open_air_without_reanalysis=no_re,
                 verdict="PASS" if r["pass"] else "FAIL")
        result["arms"][name] = r
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print({k: v.get("verdict") for k, v in result["arms"].items()})


if __name__ == "__main__":
    main()
