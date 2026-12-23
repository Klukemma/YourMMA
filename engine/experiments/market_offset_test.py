"""D1-08: can our features explain anything the closing line misses? One
pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file scored any
prediction of a 2018-or-later fight.

  The question. Every feature test so far asked "does this help our
  model?", and inside the blend the answers were all about zero. Measured
  after the fact, the market alone already scores better than the shipped
  blend. This asks the bigger question once: does ANY combination of our
  winner features add to the close? A model that starts FROM the market -
  XGBoost given the de-vigged closing price as its starting point
  (base_margin = logit of it) and learning only a correction from the
  features - is scored against the market alone.

  The fights. model_compare's frame (build_frame_symmetric: every valid
  fight, the winner features feature_cols_winner in both corner
  orientations) restricted to fights with a closing price in data/odds.csv
  (model_compare.market_probabilities: q, the red corner's no-vig chance).

  The model. For each year Y from 2018, fitted on the priced fights dated
  before 1 January Y, each fight twice: (X, base_margin logit(q), y) and
  (X swapped, logit(1 - q), 1 - y). XGBClassifier, binary:logistic,
  subsample 0.8, colsample_bytree 0.8, min_child_weight 20, seed 42, tree
  method hist; the remaining settings chosen below. A fight of Y is
  predicted both ways and the two averaged: p = (f(X, logit q) + 1 -
  f(X swapped, logit(1 - q))) / 2, symmetric by construction.

  The settings, tuned on 2011-2017 only: every combination of max_depth
  (2, 3), learning_rate (0.02, 0.05), reg_lambda (1, 10) and n_estimators
  (25, 50, 100, 200, 400) is fitted for Y = 2016 and Y = 2017 as above
  (on priced fights before Y) and scored by log loss on Y's priced fights;
  the lowest mean over the two years wins (ties to the smaller
  n_estimators, then depth, then learning rate, then lambda). Nothing
  dated 2018 or later is read to choose.

  The measure. On the priced fights of the decision set (model_compare.
  decision_set: 2018 on), model_compare.compare of the market-offset model
  against the market alone (q): log-loss delta, the wider of the event and
  the fighter bootstrap (4,000 draws, seed 0), alpha 0.05.

  The rule.
    PRIMARY  the upper end of the delta against the market alone is below 0;
    GATE     the upper end of the delta against the shipped blend
             (market_blend.blend of the shipped recipe's walk-forward chance,
             model_compare.predictions, and q) is below 0 as well.
    PASS (both) makes the market-offset model a candidate with its own ship
         plan, for priced fights only; unpriced fights keep the shipped
         model. Nothing shown changes by this test alone.
    FAIL the README says our winner features add nothing measurable to the
         close, and adds a rule: a new winner-feature idea first passes a
         check against the market's misses (experiments/residual_harness.py)
         before a model_compare arm.

  Secondary, reported and never a reason to pass: the shipped blend
  against the market alone; accuracy and Brier; by year; the chosen
  settings' tuning table; the mean |p - q| (how far the correction moves
  the price).

  Smallest detectable effect (G1-03: --dry-run tunes on 2016-2017, fits the
  2018+ years and runs scripts/power_check.py's plan_line on the model
  against the market, the market's chance as the outcome chance, without
  the outcome):
    settings chosen on 2016-2017: 100 trees, depth 2, learning rate 0.05,
    lambda 10 (log loss 0.5982 over the two tuning years);
    on 3,252 judged fights, 0.00421 log loss (predicted SE 0.00150, alpha
    0.05); the typical past effect of the blend kind is 0.00414: about at
    the edge - a fail is weak evidence of no effect smaller than that. The
    correction moves the price by 0.027 on average (mean |p - q|).

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into market_offset_test_plan.sha256 at
  registration, and main() refuses to run if any has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in market_offset_test_plan.sha256 and main() refuses
to run if it moves.

  Registered 2026-12-23 at 97566a3; run once the same day, 157 s. Result
  in market_offset_test.json, rows in market_offset_test_rows.csv.gz.
  FAIL. Settings as the dry run chose them (100 trees, depth 2, learning
  rate 0.05, lambda 10). On 3,252 priced decision-set fights in 312
  events, negative = the market-offset model is better:
    PRIMARY  against the market alone  -0.00155 [-0.00446, +0.00140]  not met
    GATE     against the shipped blend -0.00379 [-0.00696, -0.00055]  met
  The interval is the event bootstrap's; the fighter bootstrap's alone was
  [-0.00355, +0.00049]. Six of the eight years lean the model's way (2020
  -0.0052, 2021 -0.0039, 2026 -0.0036; 2019 +0.0010, 2023 +0.0002). The
  correction moves the price by 0.027 on average. Secondary: the shipped
  blend against the market alone, +0.00224 [-0.00022, +0.00461] - the
  blend is worse than the close it blends, as found before.
  Reading: our winner features add nothing MEASURABLE to the close. The
  test was at the edge of its power (0.00421 against the typical 0.00414),
  the point estimate leans toward a small gain and the interval allows one
  up to 0.0045, so this is not evidence that there is none - only that it
  is too small to see in eight years of priced fights. And the gate says
  that, if anything is used beside the close, starting from the close
  beats blending with it. Per the plan, the README now says so and adds
  the rule: a new winner-feature idea first passes a check against the
  market's misses (experiments/residual_harness.py) before a model_compare
  arm. Nothing shown changes.

    python engine/experiments/market_offset_test.py [--dry-run | --register]
"""
import argparse
import hashlib
import itertools
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE.parent / "scripts"))

import market_blend  # noqa: E402
from experiments import model_compare as mc  # noqa: E402

PLAN_FILE = Path(__file__).with_name("market_offset_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
ROWS_OUT = Path(__file__).with_name("market_offset_test_rows.csv.gz")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
TUNE_YEARS = (2016, 2017)
FIRST_TEST = 2018
GRID = {"max_depth": (2, 3), "learning_rate": (0.02, 0.05), "reg_lambda": (1.0, 10.0)}
TREES = (25, 50, 100, 200, 400)
ALPHA = 0.05
INPUTS = {"archive": mc.UFC_CSV, "odds": mc.ODDS_CSV, "feature_frame": ENGINE / "feature_frame.py",
          "model_compare": ENGINE / "experiments" / "model_compare.py", "corner_swap": ENGINE / "corner_swap.py"}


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
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}")
        moved = [k for k, v in stored["inputs"].items() if inputs.get(k) != v]
        if moved:
            raise SystemExit(f"input files moved since registration: {moved}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of market_offset_test plan_text() and of its input files, written before "
                      "the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def frame():
    fr = mc.build_frame_symmetric()
    ufc = fr["ufc"].reset_index(drop=True)
    X = fr["X"].reset_index(drop=True)
    half = X.shape[1] // 2
    out = pd.DataFrame({"fight_id": ufc["fight_id"].to_numpy(), "date": pd.to_datetime(ufc["date"]).to_numpy(),
                        "year": pd.to_datetime(ufc["date"]).dt.year.to_numpy(),
                        "event": ufc.get("event_name", pd.Series("", index=ufc.index)).to_numpy(),
                        "red": ufc["r_name"].to_numpy(), "blue": ufc["b_name"].to_numpy(),
                        "red_norm": ufc["r_name"].map(mc.norm_name).to_numpy(),
                        "blue_norm": ufc["b_name"].map(mc.norm_name).to_numpy(), "y": fr["y"]})
    out["q"] = mc.market_probabilities(out, mc.load_prices())
    return out, X.iloc[:, :half].to_numpy(float), X.iloc[:, half:].to_numpy(float)


def _fit(Xa, Xb, q, y, depth, lr, lam, trees):
    from xgboost import XGBClassifier
    model = XGBClassifier(n_estimators=trees, max_depth=depth, learning_rate=lr, reg_lambda=lam,
                          subsample=0.8, colsample_bytree=0.8, min_child_weight=20, random_state=42,
                          tree_method="hist", objective="binary:logistic", n_jobs=1, verbosity=0)
    model.fit(np.vstack([Xa, Xb]), np.concatenate([y, 1 - y]),
              base_margin=np.concatenate([_logit(q), _logit(1 - q)]))
    return model


def _predict(model, Xa, Xb, q, trees):
    p1 = model.predict_proba(Xa, base_margin=_logit(q), iteration_range=(0, trees))[:, 1]
    p2 = model.predict_proba(Xb, base_margin=_logit(1 - q), iteration_range=(0, trees))[:, 1]
    return (p1 + 1 - p2) / 2


def year_predictions(t, Xa, Xb, year, settings):
    """{trees: p} for year's priced fights, fitted on priced fights before it."""
    priced = np.isfinite(t["q"].to_numpy())
    tr = priced & (t["year"].to_numpy() < year)
    te = priced & (t["year"].to_numpy() == year)
    q, y = t["q"].to_numpy(), t["y"].to_numpy(float)
    if not te.any():                    # a year with no closing price (2025)
        return np.flatnonzero(te), {}
    depth, lr, lam = settings
    model = _fit(Xa[tr], Xb[tr], q[tr], y[tr], depth, lr, lam, max(TREES))
    return np.flatnonzero(te), {n: _predict(model, Xa[te], Xb[te], q[te], n) for n in TREES}


def tune(t, Xa, Xb):
    rows = []
    for depth, lr, lam in itertools.product(GRID["max_depth"], GRID["learning_rate"], GRID["reg_lambda"]):
        per = {n: [] for n in TREES}
        for year in TUNE_YEARS:
            idx, preds = year_predictions(t, Xa, Xb, year, (depth, lr, lam))
            y = t["y"].to_numpy(float)[idx]
            for n, p in preds.items():
                per[n].append(float(mc.log_loss_rows(y, p).mean()))
        for n in TREES:
            rows.append({"n_estimators": n, "max_depth": depth, "learning_rate": lr, "reg_lambda": lam,
                         "log_loss": float(np.mean(per[n]))})
    table = sorted(rows, key=lambda r: (round(r["log_loss"], 10), r["n_estimators"], r["max_depth"],
                                        r["learning_rate"], r["reg_lambda"]))
    return table[0], rows


def walk(t, Xa, Xb, best):
    p = np.full(len(t), np.nan)
    settings = (best["max_depth"], best["learning_rate"], best["reg_lambda"])
    for year in range(FIRST_TEST, int(t["year"].max()) + 1):
        idx, preds = year_predictions(t, Xa, Xb, year, settings)
        if len(idx):
            p[idx] = preds[best["n_estimators"]]
    return p


def shipped(t):
    """The shipped recipe's walk-forward chance, aligned to t."""
    with tempfile.TemporaryDirectory() as cache:
        base = mc.predictions(label="d108_baseline", cache_dir=cache, verbose=False)
    if base["fight_id"].duplicated().any() or not set(base["fight_id"]) <= set(t["fight_id"]):
        raise RuntimeError("the shipped walk-forward predicted other fights")
    base = base.assign(decision=mc.decision_set(base).to_numpy()).set_index("fight_id")
    p = t["fight_id"].map(base["p_model"]).to_numpy(float)
    decision = t["fight_id"].map(base["decision"]).fillna(False).to_numpy(bool)
    return p, decision


def dry_run(t):
    import power_check as pc
    rows = t[t["judged"]]
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "rows.csv"
        pd.DataFrame({"event": rows["event"], "p_market": rows["q"], "p_baseline": rows["q"],
                      "offset": rows["p_offset"]}).to_csv(f, index=False)
        line = pc.plan_line(str(f), "offset", ALPHA, "UFC win log loss, blend")
    return {"judged": int(len(rows)), "line": line,
            "mean_abs_move": float((rows["p_offset"] - rows["q"]).abs().mean())}


def judge(t):
    rows = t[t["judged"]]
    out = {"vs_market": mc.compare(rows["y"], rows["q"], rows["p_offset"], rows["event"], red=rows["red"],
                                   blue=rows["blue"], alpha=ALPHA),
           "vs_blend": mc.compare(rows["y"], rows["p_blend"], rows["p_offset"], rows["event"], red=rows["red"],
                                  blue=rows["blue"], alpha=ALPHA),
           "blend_vs_market": mc.compare(rows["y"], rows["q"], rows["p_blend"], rows["event"], red=rows["red"],
                                         blue=rows["blue"], alpha=ALPHA)}
    out["primary"] = bool(out["vs_market"]["delta"]["log_loss"]["high"] < 0)
    out["gate"] = bool(out["vs_blend"]["delta"]["log_loss"]["high"] < 0)
    out["pass"] = out["primary"] and out["gate"]
    out["by_year"] = {int(y): float((mc.log_loss_rows(g["y"], g["p_offset"]) - mc.log_loss_rows(g["y"], g["q"])).mean())
                      for y, g in rows.groupby("year")}
    out["mean_abs_move"] = float((rows["p_offset"] - rows["q"]).abs().mean())
    return out


def build():
    t, Xa, Xb = frame()
    best, table = tune(t, Xa, Xb)
    t["p_offset"] = walk(t, Xa, Xb, best)
    p_model, decision = shipped(t)
    t["p_model"] = p_model
    t["p_blend"] = [market_blend.blend(m, k if np.isfinite(k) else None) for m, k in zip(p_model, t["q"])]
    t["judged"] = decision & np.isfinite(t["q"].to_numpy()) & np.isfinite(t["p_offset"].to_numpy())
    return t, best, table


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="tune and fit, score nothing from 2018 on")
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
    t, best, table = build()
    if a.dry_run:
        print(json.dumps({"settings": best, **dry_run(t)}, indent=1))
        return
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "settings": best,
              "tuning": table}
    result.update(judge(t))
    result["verdict"] = "PASS" if result["pass"] else "FAIL"
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    t.drop(columns=["date"]).to_csv(ROWS_OUT, index=False, float_format="%.6f")
    for k in ("vs_market", "vs_blend", "blend_vs_market"):
        d = result[k]["delta"]["log_loss"]
        print(f"  {k:<16} {d['mean']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}]")
    print(result["verdict"])


if __name__ == "__main__":
    main()
