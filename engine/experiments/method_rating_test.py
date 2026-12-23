"""D1-14: does the rating get better if it learns from how a fight was won?
One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file scored any arm.

  The question. The fighter rating (TrueSkill: r_mu_pre, r_sigma_pre,
  r_mmr_pre and the blue corner's; the model's strongest inputs) moves as
  far after a split decision as after a first-round knockout: rate_1v1
  sees win or loss. engine/method_rating.py scales each update by a weight
  for the kind of win, in a fixed order: round-1 finish >= later finish >=
  unanimous decision >= majority >= split. A split decision is close to a
  coin; counting it as a full win makes the rating chase judging noise.

  The weights, fitted before this plan was written and frozen here:
  method_rating.fit_steps on the archive's bouts dated before 2018, the
  rating's own log loss (its TrueSkill win chance, beta 5.0) on the
  decisive 2011-2017 bouts, Powell from (0.2, 0.1, 0.1, 0.1, 0.1):
      split 0.000, majority 0.231, unanimous 0.510, later finish 0.510,
      round-1 finish 0.544
  (rating log loss 2011-2017: 0.6760, against 0.6946 with every weight 1;
  Powell stopped at its 600-replay limit, and the loss is flat in the
  majority weight: other starts gave 0.17-0.23 at the same loss to 1e-5).
  A split decision moves nothing; the rest move about half as far as
  rate_1v1. The run refits them and refuses to go on if they differ from
  these by more than 0.005.

  The arms. The archive (data/UFC_with_mmr_rebuilt_dedup.csv) with its six
  rating columns replaced (method_rating.with_ratings):
    U  method_rating.replay with every weight 1 - ratings.replay, the
       same machinery unweighted (the shipped columns cannot be
       reproduced bit for bit: ratings.py says why);
    W  method_rating.replay with the weights above.
  and BASE, the archive as it ships. Each through model_compare.predictions
  (the shipped recipe, symmetric, walk-forward by year from 2011, seed 42).

  The fights. model_compare.decision_set (models fitted on 4,000+ earlier
  fights: 2018 on). Model alone: every such fight. Blend: those priced in
  data/odds.csv, market_blend.blend (0.75 market).

  The measure. model_compare.compare, log-loss delta, the wider of the
  event and the fighter bootstrap (4,000 draws, seed 0), alpha 0.05.

  The rule. candidate_features' two-part rule on W against U - the weighting
  alone, everything else equal:
    (a) the model-alone delta's upper end is below 0, and
    (b) the blend delta's mean is at most 0 and its upper end at most
        +0.002;
  and a gate, W against BASE, because shipping replaces what ships: the
  blend delta's upper end at most +0.002.
    PASS (a, b and the gate) earns the weighted rating's way into the
         archive's rating columns and the sync's rating step, in a change of
         its own. Nothing shown changes by this test alone.
    FAIL the result is recorded; the rating stays as it is.

  Secondary, reported and never a reason to pass: U against BASE (what the
  replay alone costs or gains); accuracy and Brier; every predicted year;
  each year of the decision set; the rating's own log loss on 2018 on for
  U and W.

  Smallest detectable effect (G1-03: --dry-run fits the arms and runs
  scripts/power_check.py's plan_line on W against U without the outcome):
    model alone, alpha 0.05, on 4,510 rows: 0.00339 log loss (predicted SE
    0.00121); the typical past effect of the kind is 0.00163: UNDERPOWERED
    for the model-alone bar - a fail of rule (a) is not evidence of no
    effect.
    blend, on 3,252 priced rows: 0.00097 (predicted SE 0.00035); typical
    past effect 0.00414: the test can see it.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into method_rating_test_plan.sha256 at
  registration, and main() refuses to run if any has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in method_rating_test_plan.sha256 and main() refuses
to run if it moves.

  Registered 2026-12-23 at 51ed7f8; run once the same day, 322 s. Result in
  method_rating_test.json, rows in method_rating_test_rows.csv.gz.
  FAIL. The weights refitted at the run matched the frozen ones (split
  0.000, majority 0.231, unanimous 0.510, later 0.510, r1 0.544).
  On the 4,510 decision fights (3,252 priced), W against U, positive =
  the weighted rating is worse:
    model alone  +0.00059  [-0.00166, +0.00279]   rule (a) not met
    blend        +0.00038  [-0.00024, +0.00102]   rule (b) not met (mean > 0)
  W against the shipped features (the gate): blend +0.00034 [-0.00029,
  +0.00099], under the +0.002 bar, but the gate only matters after a pass.
  U against shipped: -0.00008 / -0.00005, the replay itself changes
  nothing, as it should.
  What it means: the weighted rating is a better rating on its own - its
  win-chance log loss 2018 on is 0.6804 against 0.6968 for the unweighted
  replay and 0.6941 for the shipped ratings - but the model already reads
  how fights were won through its other features (finish rates, decision
  share, strike and control differentials), so adding it to the model
  adds nothing measurable. The model-alone bar was underpowered (0.00339
  against a typical 0.00163) and the blend bar was not: the blend reading
  rules out a gain larger than 0.00024. Nothing ships; method_rating.py
  stays as the test's replay.

    python engine/experiments/method_rating_test.py [--dry-run | --register]
"""
import argparse
import hashlib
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
import method_rating as mr  # noqa: E402
from experiments import model_compare as mc  # noqa: E402

PLAN_FILE = Path(__file__).with_name("method_rating_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
ROWS_OUT = Path(__file__).with_name("method_rating_test_rows.csv.gz")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
FROZEN = {"split": 0.000, "majority": 0.231, "unanimous": 0.510, "later": 0.510, "r1": 0.544}
TOLERANCE = 0.005
ALPHA = 0.05
NO_HARM = 0.002
INPUTS = {"archive": mc.UFC_CSV, "odds": mc.ODDS_CSV, "method_rating": ENGINE / "method_rating.py",
          "ratings": ENGINE / "ratings.py", "feature_frame": ENGINE / "feature_frame.py",
          "model_compare": ENGINE / "experiments" / "model_compare.py"}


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
              "note": "sha256 of method_rating_test plan_text() and of its input files, written before "
                      "the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def fitted_weights(raw):
    steps, loss, loss_one, evals = mr.fit_steps(raw)
    w = mr.weights_from_steps(steps)
    off = {k: round(w[k] - FROZEN[k], 4) for k in FROZEN if abs(w[k] - FROZEN[k]) > TOLERANCE}
    return w, {"loss": loss, "loss_every_weight_1": loss_one, "replays": evals, "differs": off}


def walk(raw, weights, cache):
    arms = {"BASE": raw, "U": mr.with_ratings(raw, mr.replay(raw)),
            "W": mr.with_ratings(raw, mr.replay(raw, weights))}
    out = {k: mc.predictions(raw=v, label=f"d114_{k}", cache_dir=cache, verbose=False) for k, v in arms.items()}
    for k in ("U", "W"):
        if not (out[k]["fight_id"].to_numpy() == out["BASE"]["fight_id"].to_numpy()).all():
            raise RuntimeError(f"arm {k} predicted other fights than the baseline")
    return out, arms


def table(frames):
    base = frames["BASE"]
    t = base[["fight_id", "date", "year", "event", "red", "blue", "y", "train_rows", "p_market"]].copy()
    t["decision"] = mc.decision_set(base).to_numpy()
    for name, f in frames.items():
        t[f"p_{name}"] = f["p_model"].to_numpy()
        t[f"b_{name}"] = [market_blend.blend(m, k if np.isfinite(k) else None)
                          for m, k in zip(f["p_model"], t["p_market"])]
    return t


def dry_run(t):
    import power_check as pc
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for scope, rows, prefix in (("model", t[t["decision"]], "p_"),
                                    ("blend", t[t["decision"] & np.isfinite(t["p_market"])], "b_")):
            f = Path(tmp) / f"{scope}.csv"
            q = rows["p_market"].where(np.isfinite(rows["p_market"]), rows[f"p_U"])
            pd.DataFrame({"event": rows["event"].to_numpy(), "p_market": q.to_numpy(),
                          "p_baseline": rows[f"{prefix}U"].to_numpy(), "W": rows[f"{prefix}W"].to_numpy()}
                         ).to_csv(f, index=False)
            kind = "UFC win log loss, " + ("model alone" if scope == "model" else "blend")
            out[scope] = {"line": pc.plan_line(str(f), "W", ALPHA, kind), "rows": int(len(rows))}
    return out


def _compare(rows, base, cand, prefix):
    return mc.compare(rows["y"], rows[f"{prefix}{base}"], rows[f"{prefix}{cand}"], rows["event"],
                      red=rows["red"], blue=rows["blue"], alpha=ALPHA)


def judge(t, raw, arms):
    dec = t[t["decision"]]
    priced = dec[np.isfinite(dec["p_market"])]
    out = {"alpha": ALPHA}
    for name, base, cand in (("W_vs_U", "U", "W"), ("W_vs_BASE", "BASE", "W"), ("U_vs_BASE", "BASE", "U")):
        out[name] = {"model": _compare(dec, base, cand, "p_"), "blend": _compare(priced, base, cand, "b_"),
                     "all_years_model": _compare(t, base, cand, "p_")["delta"]["log_loss"],
                     "by_year": {int(y): float((mc.log_loss_rows(g["y"], g[f"p_{cand}"])
                                                - mc.log_loss_rows(g["y"], g[f"p_{base}"])).mean())
                                 for y, g in dec.groupby("year")}}
    m = out["W_vs_U"]["model"]["delta"]["log_loss"]
    b = out["W_vs_U"]["blend"]["delta"]["log_loss"]
    g = out["W_vs_BASE"]["blend"]["delta"]["log_loss"]
    out["rule"] = {"a_model_upper_below_0": bool(m["high"] < 0),
                   "b_blend_mean_le_0_upper_le_0002": bool(b["mean"] <= 0 and b["high"] <= NO_HARM),
                   "gate_blend_vs_shipped_upper_le_0002": bool(g["high"] <= NO_HARM)}
    out["pass"] = all(out["rule"].values())
    out["rating_log_loss_2018_on"] = {k: mr.rating_log_loss(raw, arms[k][["r_mu_pre", "r_sigma_pre", "b_mu_pre",
                                                                          "b_sigma_pre"]], (2018, 2100))
                                      for k in ("BASE", "U", "W")}
    out["registry"] = [
        {"arm": f"{name} {scope}", "kind": "UFC win log loss, " + ("model alone" if scope == "model" else "blend"),
         "n": out[name][scope]["n"], "effect": out[name][scope]["delta"]["log_loss"]["mean"],
         "lo": out[name][scope]["delta"]["log_loss"]["low"], "hi": out[name][scope]["delta"]["log_loss"]["high"],
         "alpha": ALPHA, "se": (out[name][scope]["delta"]["log_loss"]["high"]
                                - out[name][scope]["delta"]["log_loss"]["low"]) / (2 * 1.959964),
         "better": "lower"}
        for name in ("W_vs_U",) for scope in ("model", "blend")]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="fit the arms, score none")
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
    raw = mc.load_archive()
    weights, fit = fitted_weights(raw)
    if fit["differs"]:
        raise SystemExit(f"the refitted weights differ from the plan's: {fit['differs']}")
    with tempfile.TemporaryDirectory() as cache:
        frames, arms = walk(raw, weights, cache)
    t = table(frames)
    if a.dry_run:
        print(json.dumps({"weights": weights, "fit": fit, **dry_run(t)}, indent=1))
        return
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "weights": weights, "fit": fit}
    result.update(judge(t, raw, arms))
    result["verdict"] = "PASS" if result["pass"] else "FAIL"
    result.update(decision_fights=int(t["decision"].sum()),
                  priced_decision_fights=int((t["decision"] & np.isfinite(t["p_market"])).sum()),
                  seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    t.to_csv(ROWS_OUT, index=False, float_format="%.6f")
    print(result["verdict"], json.dumps(result["rule"]))
    for name in ("W_vs_U", "W_vs_BASE", "U_vs_BASE"):
        for scope in ("model", "blend"):
            d = result[name][scope]["delta"]["log_loss"]
            print(f"  {name:<10} {scope:<5} {d['mean']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}]")


if __name__ == "__main__":
    main()
