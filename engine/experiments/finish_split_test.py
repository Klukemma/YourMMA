"""D1-12: is the market-trained estimator's KO-vs-submission split better
than the model's own? One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file scored either
split against how any fight ended.

  The question. Under the app's finish bar ("if it ends early, KO x% /
  submission y%") the split comes from the model's three-way method chances
  (predict_card: xgb_method_prod, class-weighted; the distilled finish
  chance and the calibration replace its P(finish) and keep its split, and
  the cage-control step moves KO and submission in proportion). That split
  was never measured. method_price.py, the estimator taught on the books'
  six-way method prices and already used live for the prop estimates, gives
  a split too. If it predicts how finishes end better, the bar's split, the
  finish bar and the prop estimates all come from one market-taught source.

  What was seen before. method_price_fit.py measured the estimator's PRICE
  error on 2021-2024 (against prop prices, never outcomes). method_blend
  measured the market against the model on finish-or-distance (AUC 0.660
  against 0.594). Nobody has scored either split against KO vs submission.

  The fights. Archive bouts (engine/data/UFC_with_mmr_rebuilt_dedup.csv)
  dated 2021-01-01 to 2024-12-31 that ended by KO/TKO or by submission
  (feature_frame's target_method), that are rows of
  experiments/parlay_legs.csv.gz (joined by fight_id) with a closing
  moneyline method_price can read (moneyline_chance of dec_red_close,
  dec_blue_close not None). Decisions, draws and no contests give no row.

  The two splits, for the chance r = P(KO/TKO | the fight is finished):
    MODEL   walk-forward by year Y: an XGBoost three-way classifier as
            predict_card fits xgb_method_prod (500 trees, depth 5, eta 0.05,
            subsample and colsample 0.8, alpha 0.1, lambda 1.0, seed 42,
            softprob, early stopping 50 rounds on the last 10% by date,
            class weights n / (3 x class count) on the first 90%) on every
            valid archive bout with a three-way method dated before 1
            January Y, all of feature_frame's feature_cols (as X_valid).
            r = P(KO/TKO) / (P(KO/TKO) + P(Submission)).
    MARKET  method_price.fit_before(Y): the estimator refitted on the
            six-way books dated before 1 January Y at the dev choice in
            data/method_price.json (alpha 10, 3 prior fights; chosen on
            2016-2020). Features of the fight as method_price reads them:
            the closing moneyline's no-vig chance, division and scheduled
            rounds from the archive, both records from parlay_legs.
            r = (c_red KO + c_blue KO) / (c_red KO + c_blue KO + c_red Sub
            + c_blue Sub), c the estimate's market_chance.

  The measure. y = 1 for KO/TKO, 0 for submission. Per fight
  d = log loss of MARKET's r minus MODEL's r (clipped to [0.001, 0.999]).
  The mean of d over the fights, and its standard error two ways: per fight
  (each fight is one row) and clustered by event (event name and date),
  CR1. The wider of the two gives the interval, z = 1.959964.

  The rule. PASS only if the upper bound is below 0.
    PASS  the app's split under the finish bar comes from method_price for
          every bout with a moneyline, and says so; a bout with none keeps
          the model's split and is labelled as the model's.
    FAIL  nothing changes; the result is recorded.

  Secondary, reported and never a reason to pass: each split's log loss and
  accuracy at a half; a constant split (the KO share of finishes in the
  years before Y) beside both; by year; the mean r of each against the KO
  share that happened; the fighter-pair-free check that the two splits
  rank fights the same way (Spearman between them).

  Smallest detectable effect (G1-03: from --dry-run, which makes both
  splits on the judged fights and scores neither. scripts/power_check.py's
  predicted_se reads the two predictions and the market's split as the
  outcome chance, events as clusters; the fights are chosen by whether they
  finished, read from the archive, never by how):
    0.0225 log loss per fight (predicted SE 0.0080) on 858 fights in
    167 events; the mean |r(MARKET) - r(MODEL)| is 0.090.
  For scale: the model's split is uncalibrated, so the gap between the two
  can be large; a fail smaller than this is not evidence that the
  estimator's split is no better. The kind "UFC KO vs submission log loss"
  has no past effects in scripts/registered/registry.json: no yardstick.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into finish_split_test_plan.sha256 at
  registration, and main() refuses to run if any has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in finish_split_test_plan.sha256 and main() refuses
to run if it moves.

  Run once, 2026-12-23 (plan sha256 a42cfe7b6905, registered and pushed at
  57f5859 before the run). Result in finish_split_test.json, per-fight rows
  in finish_split_test_rows.csv.gz. PASS.
    858 finished fights in 167 events, 2021-2024. Log loss of the
    KO-vs-submission split: the estimator's 0.617, the model's 0.650.
    Mean d -0.0338, interval -0.0494 to -0.0182 (the per-fight SE, 0.0080,
    was the wider; event-clustered 0.0072).
  Secondary: the model's split scored no better than a constant (the KO
  share of earlier years' finishes, 0.650); the estimator beat the model
  in each year (d -0.031, -0.039, -0.036, -0.027). Accuracy at a half:
  estimator 66.4%, model 61.5%, constant 64.8%. 64.8% of the finishes were
  KO/TKO; the estimator's mean r 0.623, the model's 0.576. The two rank
  fights alike (Spearman 0.72).
  What ships, as the plan says: the split under the finish bar comes from
  method_price for every bout with a moneyline (app_export's finish_split,
  "market-trained estimate"); a bout with none keeps the model's split,
  labelled as the model's.

    python engine/experiments/finish_split_test.py [--dry-run | --register]
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE.parent / "scripts"))

import method_price as mp  # noqa: E402

PLAN_FILE = Path(__file__).with_name("finish_split_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
ROWS_OUT = Path(__file__).with_name("finish_split_test_rows.csv.gz")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
ARCHIVE = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
LEGS = ENGINE / "experiments" / "parlay_legs.csv.gz"
COEFFS = ENGINE / "data" / "method_price.json"
YEARS = (2021, 2022, 2023, 2024)
CLASSES = ("Decision", "KO/TKO", "Submission")
Z = 1.959964
INPUTS = {"archive": ARCHIVE, "parlay_legs": LEGS, "method_price": COEFFS}


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in INPUTS.items()}


def check_plan(path=None, register=False):
    path = Path(path or PLAN_FILE)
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
              "note": "sha256 of finish_split_test plan_text() and of its input files, written "
                      "before the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the frame

def frame():
    """(ufc valid rows with target_method, X with feature_cols), date-sorted."""
    import feature_frame
    raw = pd.read_csv(ARCHIVE, low_memory=False)
    with contextlib.redirect_stdout(io.StringIO()):
        built = feature_frame.build(raw)
    ufc = built["ufc"]
    valid = ufc["target_win"].notna().to_numpy()
    ufc = ufc.loc[valid].reset_index(drop=True).copy()
    X = built["X"].loc[valid].reset_index(drop=True).astype(float)
    ufc["date"] = pd.to_datetime(ufc["date"])
    return ufc, X


def model_split(ufc, X, years=YEARS):
    """{row index: r} for every row of a judged year with a three-way method
    target, walk-forward by year (the plan's MODEL)."""
    from xgboost import XGBClassifier
    has = ufc["target_method"].isin(CLASSES).to_numpy()
    code = {c: i for i, c in enumerate(CLASSES)}
    y_all = ufc["target_method"].map(code)
    out = {}
    for year in years:
        train = has & (ufc["date"].dt.year < year).to_numpy()
        test = has & (ufc["date"].dt.year == year).to_numpy()
        Xt, yt = X.to_numpy()[train], y_all.to_numpy()[train].astype(int)
        n = len(yt)
        end = int(n * 0.90)
        counts = Counter(yt[:end])
        w = np.array([end / (3 * counts[v]) for v in yt[:end]])
        model = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                              objective="multi:softprob", num_class=3, random_state=42,
                              eval_metric="mlogloss", verbosity=0, early_stopping_rounds=50, n_jobs=1)
        model.fit(Xt[:end], yt[:end], sample_weight=w, eval_set=[(Xt[end:], yt[end:])], verbose=False)
        p = model.predict_proba(X.to_numpy()[test])
        ko, sub = p[:, code["KO/TKO"]], p[:, code["Submission"]]
        for i, r in zip(np.flatnonzero(test), ko / (ko + sub)):
            out[int(i)] = float(r)
    return out


def market_split(legs_row, archive_row, model):
    """r from method_price for one fight, or None without a moneyline."""
    p = mp.moneyline_chance(legs_row["dec_red_close"], legs_row["dec_blue_close"])
    if p is None:
        return None
    feats = {"p_red": p, "division": archive_row.get("division"),
             "rounds_scheduled": mp._rounds(archive_row.get("total_rounds")),
             "facts_red": mp._facts(legs_row["facts_red"]), "facts_blue": mp._facts(legs_row["facts_blue"])}
    est = mp.predict(feats, model)
    ko = est["red"]["KO/TKO"]["market_chance"] + est["blue"]["KO/TKO"]["market_chance"]
    sub = est["red"]["Submission"]["market_chance"] + est["blue"]["Submission"]["market_chance"]
    return ko / (ko + sub)


def judged_rows(ufc, X):
    """The plan's fights with both splits (and the outcome column, which
    only judge() reads)."""
    legs = pd.read_csv(LEGS, usecols=["fight_id", "dec_red_close", "dec_blue_close", "facts_red", "facts_blue"])
    legs = legs.drop_duplicates("fight_id").set_index("fight_id")
    finished = ufc["target_method"].isin(("KO/TKO", "Submission")) & ufc["date"].dt.year.isin(YEARS)
    model_r = model_split(ufc, X)
    rows_mp = mp.fit_rows()
    fits = {y: mp.fit_before(y, rows_mp) for y in YEARS}
    out = []
    for i in np.flatnonzero(finished.to_numpy()):
        row = ufc.iloc[i]
        fid = row["fight_id"]
        if fid not in legs.index or i not in model_r:
            continue
        r_mp = market_split(legs.loc[fid], row, fits[int(row["date"].year)])
        if r_mp is None:
            continue
        out.append({"fight_id": fid, "date": row["date"].date().isoformat(), "year": int(row["date"].year),
                    "event": f"{row.get('event_name', '')}|{row['date'].date().isoformat()}",
                    "r_model": model_r[i], "r_market": r_mp, "y": int(row["target_method"] == "KO/TKO")})
    return pd.DataFrame(out)


def constant_split(ufc, year):
    prior = ufc[(ufc["date"].dt.year < year) & ufc["target_method"].isin(("KO/TKO", "Submission"))]
    return float((prior["target_method"] == "KO/TKO").mean())


# ---------------------------------------------------------------- scoring

def _loss(p, y):
    p = np.clip(np.asarray(p, float), 0.001, 0.999)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def clustered_se(d, groups):
    d = np.asarray(d, float)
    g = pd.Series(d - d.mean()).groupby(np.asarray(groups)).sum().to_numpy()
    G, n = len(g), len(d)
    return math.sqrt((g ** 2).sum() * G / (G - 1)) / n if G > 1 else float("nan"), G


def dry_run(t):
    import power_check as pc
    se = pc.predicted_se(t["r_model"].tolist(), t["r_market"].tolist(), t["r_market"].tolist(),
                         t["event"].tolist())
    return {"fights": int(len(t)), "events": int(t["event"].nunique()), "predicted_se": se,
            "smallest_detectable": pc.mde(se, 0.05),
            "mean_abs_gap": float((t["r_market"] - t["r_model"]).abs().mean())}


def judge(t, ufc):
    y = t["y"].to_numpy()
    d = _loss(t["r_market"], y) - _loss(t["r_model"], y)
    mean = float(d.mean())
    se_fight = float(d.std(ddof=1) / math.sqrt(len(d)))
    se_event, G = clustered_se(d, t["event"])
    se = max(se_fight, se_event)
    out = {"fights": int(len(t)), "events": int(G), "mean_d": mean, "se_fight": se_fight,
           "se_event": se_event, "lo": mean - Z * se, "hi": mean + Z * se}
    out["pass"] = bool(out["hi"] < 0)
    const = np.array([constant_split(ufc, yr) for yr in t["year"]])
    for name, r in (("market", t["r_market"].to_numpy()), ("model", t["r_model"].to_numpy()), ("constant", const)):
        out[name] = {"log_loss": float(_loss(r, y).mean()), "accuracy": float(((r >= 0.5) == (y == 1)).mean()),
                     "mean_r": float(r.mean())}
    out["ko_share"] = float(y.mean())
    out["by_year"] = [{"year": int(yr), "fights": int(len(g)),
                       "mean_d": float((_loss(g["r_market"], g["y"]) - _loss(g["r_model"], g["y"])).mean())}
                      for yr, g in t.groupby("year")]
    out["spearman_market_model"] = float(t["r_market"].rank().corr(t["r_model"].rank()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="both splits made, neither scored")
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
    ufc, X = frame()
    t = judged_rows(ufc, X)
    if a.dry_run:
        print(json.dumps(dry_run(t), indent=1))
        return
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "z": Z,
              "years": list(YEARS)}
    result.update(judge(t, ufc))
    result["verdict"] = "PASS" if result["pass"] else "FAIL"
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    t.to_csv(ROWS_OUT, index=False, float_format="%.6f")
    print(result["verdict"], round(result["mean_d"], 4), round(result["lo"], 4), round(result["hi"], 4))


if __name__ == "__main__":
    main()
