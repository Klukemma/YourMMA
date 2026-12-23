"""D1-16: can the winner model lose its hand-typed features without harm?
One pre-registered removal test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file scored any arm.

  The question. Two kinds of winner feature rest on numbers typed by hand,
  not fitted: archetype_matchup and archetype_clash come from a 5 x 5 style
  table (feature_frame.py, the archetype block), and prime_wc_diff from
  hand-typed peak-age windows per weight class (feature_frame.py, the
  WC-aware prime block). Rule 2 says nothing that moves a number ships
  unmeasured; these predate it. On their own they barely beat a coin
  (single-feature AUC 0.529 and 0.513 for the two archetype columns). Raw
  age stays in, and the trees can bend it. If removing them does no harm,
  they go, and the model carries fewer typed numbers.

  (Part (c) of D1-16, the manual +-2% cage-size and altitude adjustments in
  predict_card's CONTEXT_ADJUSTMENTS, is not measured here: it can never
  be. It is deleted in the same change, as approved, and the live cards
  that set either key are listed in the commit.)

  The arms. Each is the shipped recipe (model_compare.predictions, recipe
  "symmetric": swap-augmented LR + RF + XGB, symmetrised, Platt; walk-
  forward by year from 2011, seed 42) on the winner features
  (feature_frame's feature_cols_winner) with columns removed:
    A   archetype_matchup, archetype_clash
    B   prime_wc_diff
    AB  all three
  against the BASELINE, the same recipe on every winner feature, refitted
  here by the same code on the same bytes.

  The fights. model_compare.decision_set: every predicted fight whose
  models were fitted on at least 4,000 earlier fights (2018 onward on this
  archive). Model alone: every such fight. Blend: those with a closing
  price in data/odds.csv (model_compare.market_probabilities), blended as
  the app does, market_blend.blend (0.75 market).

  The measure. model_compare.compare per arm against the baseline, log loss
  delta (arm minus baseline), the interval the wider of the event and the
  fighter bootstrap (4,000 draws, seed 0), alpha 0.05 / 3 (three arms).

  The rule. An arm DOES NO HARM if the upper end of its log-loss interval
  is at most +0.002, both for the model alone and in the blend.
    Ship: A and B both do no harm and AB does no harm -> all three go.
          A and B both do no harm and AB does not -> only the one with the
          smaller blend mean delta goes (then the smaller model-alone mean).
          One of A, B does no harm -> that one goes.
          Neither -> nothing changes; the result is recorded.
    What goes leaves feature_cols_winner only. The method, finish and
    round models (which see every feature, and were not measured here)
    keep them, and the report says so.

  Secondary, reported and never a reason to pass: accuracy and Brier
  deltas; every predicted year (2011 on); each year of the decision set.

  Smallest detectable effect (G1-03: --dry-run fits the arms, writes their
  held-out chances beside the baseline's and the market's without the
  outcome, and runs scripts/power_check.py's plan_line on them; no arm is
  scored):
    model alone, alpha 0.0167, on 4,510 rows: A 0.00144 (predicted SE
    0.00045), B 0.00242 (SE 0.00075), AB 0.00242 (SE 0.00075); the
    typical past effect of the kind is 0.00390: the test can see it.
    blend, on 3,252 priced rows: A 0.00042 (SE 0.00013), B 0.00068
    (SE 0.00021), AB 0.00069 (SE 0.00021); typical past effect 0.00421.
  For a removal the question is the reverse - is the interval narrow
  enough to show "no worse than +0.002"? For an arm that truly changes
  nothing, the upper end lands about 2.394 predicted SEs above zero. In the
  blend that is under 0.0006 for every arm. For the model alone it is
  0.0011 for A, which passes at a true zero about 98% of the time, but
  0.0018 for B and AB, which pass at a true zero only about 61% of the
  time (more rarely if the bootstrap is wider than predicted). So a fail of
  A is evidence of harm; a fail of B or AB on the model-alone bar may be
  too few fights, and the result will say which.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into hand_typed_test_plan.sha256 at registration,
  and main() refuses to run if any has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in hand_typed_test_plan.sha256 and main() refuses to
run if it moves.

  Run once, 2026-12-23 (plan sha256 6456b0c4ffff, registered and pushed at
  ed59550 before the run; 561 s). Result in hand_typed_test.json, rows in
  hand_typed_test_rows.csv.gz. 4,510 decision-set fights, 3,252 priced.
  Log-loss delta, arm minus baseline, alpha 0.0167, wider interval:
    A   model +0.00056 [-0.00058, +0.00169]   blend +0.00009 [-0.00023, +0.00042]
    B   model +0.00119 [-0.00056, +0.00300]   blend +0.00052 [+0.00002, +0.00100]
    AB  model +0.00125 [-0.00053, +0.00319]   blend +0.00064 [+0.00014, +0.00114]
  VERDICT: REMOVE archetype_matchup and archetype_clash (A does no harm on
  both bars; B and AB fail the model-alone bar, so the plan's "one of A, B"
  case applies). prime_wc_diff stays. B's model-alone interval is too wide
  to tell (it spans zero), but its blend interval lies just above zero, so
  the age-prime windows seem to carry a little the market does not; they
  stay typed by hand, measured now rather than assumed.
  Shipped: feature_frame's WINNER_REMOVED drops the two columns from
  feature_cols_winner only; the method, finish and round models keep them.

    python engine/experiments/hand_typed_test.py [--dry-run | --register]
"""
import argparse
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
ROOT = ENGINE.parent
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ROOT / "scripts"))

import market_blend  # noqa: E402
from experiments import model_compare as mc  # noqa: E402

PLAN_FILE = Path(__file__).with_name("hand_typed_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
ROWS_OUT = Path(__file__).with_name("hand_typed_test_rows.csv.gz")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
ARMS = {"A": ("archetype_matchup", "archetype_clash"), "B": ("prime_wc_diff",),
        "AB": ("archetype_matchup", "archetype_clash", "prime_wc_diff")}
ALPHA = 0.05 / 3
NO_HARM = 0.002
Z = NormalDist().inv_cdf(1 - ALPHA / 2)
INPUTS = {"archive": mc.UFC_CSV, "odds": mc.ODDS_CSV,
          "feature_frame": ENGINE / "feature_frame.py", "model_compare": ENGINE / "experiments" / "model_compare.py",
          "symmetry": ENGINE / "experiments" / "symmetry.py", "corner_swap": ENGINE / "corner_swap.py"}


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
              "note": "sha256 of hand_typed_test plan_text() and of its input files, written before "
                      "the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def without(drop):
    def features(built):
        cols = [c for c in built["feature_cols_winner"] if c not in drop]
        missing = [c for c in drop if c not in built["feature_cols_winner"]]
        if missing:
            raise KeyError(f"not winner features: {missing}")
        return built["X"][cols]
    return features


def walk(cache):
    """{"baseline": frame, arm: frame} - every arm's walk-forward."""
    out = {"baseline": mc.predictions(label="d116_baseline", cache_dir=cache, verbose=False)}
    for arm, drop in ARMS.items():
        out[arm] = mc.predictions(features=without(drop), label=f"d116_{arm}", cache_dir=cache, verbose=False)
    base = out["baseline"]
    for arm in ARMS:
        if not (out[arm]["fight_id"].to_numpy() == base["fight_id"].to_numpy()).all():
            raise RuntimeError(f"arm {arm} predicted other fights than the baseline")
    return out


def table(frames):
    """One row per predicted fight: the baseline's and each arm's chance,
    the market's, the blends, the decision-set flag (and y, which only
    judge() reads)."""
    base = frames["baseline"]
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
            q = rows["p_market"].where(np.isfinite(rows["p_market"]), rows["p_baseline"])
            pd.DataFrame({"event": rows["event"].to_numpy(), "p_market": q.to_numpy(),
                          "p_baseline": rows[f"{prefix}baseline"].to_numpy(),
                          **{a: rows[f"{prefix}{a}"].to_numpy() for a in ARMS}}).to_csv(f, index=False)
            kind = "UFC win log loss, " + ("model alone" if scope == "model" else "blend")
            out[scope] = {a: pc.plan_line(str(f), a, ALPHA, kind) for a in ARMS}
            out[scope]["rows"] = int(len(rows))
    return out


def judge(t):
    dec = t[t["decision"]]
    priced = dec[np.isfinite(dec["p_market"])]
    out = {"alpha": ALPHA, "no_harm": NO_HARM, "arms": {}}
    for arm in ARMS:
        res = {}
        for scope, rows, prefix in (("model", dec, "p_"), ("blend", priced, "b_")):
            res[scope] = mc.compare(rows["y"], rows[f"{prefix}baseline"], rows[f"{prefix}{arm}"], rows["event"],
                                    red=rows["red"], blue=rows["blue"], alpha=ALPHA)
        res["no_harm"] = bool(all(res[s]["delta"]["log_loss"]["high"] <= NO_HARM for s in ("model", "blend")))
        # Which kind of fail: harm shown (an interval wholly above zero), or
        # an interval too wide to show "no worse than +0.002".
        res["reading"] = {}
        for s_ in ("model", "blend"):
            d = res[s_]["delta"]["log_loss"]
            res["reading"][s_] = ("no harm" if d["high"] <= NO_HARM else
                                  "harm: the interval is wholly above zero" if d["low"] > 0 else
                                  "too wide to tell: the interval spans zero and reaches past +0.002")
        allyears = t
        res["all_years_model"] = mc.compare(allyears["y"], allyears["p_baseline"], allyears[f"p_{arm}"],
                                            allyears["event"], red=allyears["red"], blue=allyears["blue"],
                                            alpha=ALPHA)["delta"]["log_loss"]
        res["by_year"] = {int(y): float((mc.log_loss_rows(g["y"], g[f"p_{arm}"])
                                         - mc.log_loss_rows(g["y"], g["p_baseline"])).mean())
                          for y, g in dec.groupby("year")}
        out["arms"][arm] = res
    a, b, ab = (out["arms"][k]["no_harm"] for k in ("A", "B", "AB"))
    if a and b and ab:
        ship = ["A", "B"]
    elif a and b:
        key = lambda k: (out["arms"][k]["blend"]["delta"]["log_loss"]["mean"],   # noqa: E731
                         out["arms"][k]["model"]["delta"]["log_loss"]["mean"])
        ship = [min(("A", "B"), key=key)]
    else:
        ship = [k for k, ok in (("A", a), ("B", b)) if ok]
    out["remove"] = sorted({c for k in ship for c in ARMS[k]})
    out["verdict"] = ("REMOVE " + ", ".join(out["remove"])) if out["remove"] else "KEEP ALL"
    out["registry"] = [
        {"arm": f"{arm} {scope}", "kind": "UFC win log loss, " + ("model alone" if scope == "model" else "blend"),
         "n": res[scope]["n"], "effect": res[scope]["delta"]["log_loss"]["mean"],
         "lo": res[scope]["delta"]["log_loss"]["low"], "hi": res[scope]["delta"]["log_loss"]["high"],
         "alpha": ALPHA, "se": (res[scope]["delta"]["log_loss"]["high"] - res[scope]["delta"]["log_loss"]["low"])
         / (2 * Z), "better": "lower"}
        for arm, res in out["arms"].items() for scope in ("model", "blend")]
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
    with tempfile.TemporaryDirectory() as cache:
        t = table(walk(cache))
    if a.dry_run:
        print(json.dumps(dry_run(t), indent=1))
        return
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    result.update(judge(t))
    result.update(decision_fights=int(t["decision"].sum()),
                  priced_decision_fights=int((t["decision"] & np.isfinite(t["p_market"])).sum()),
                  seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    t.drop(columns=["y"]).assign(y=t["y"]).to_csv(ROWS_OUT, index=False, float_format="%.6f")
    print(result["verdict"])
    for arm, res in result["arms"].items():
        for scope in ("model", "blend"):
            d = res[scope]["delta"]["log_loss"]
            print(f"  {arm:>2} {scope:<5} {d['mean']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}]")


if __name__ == "__main__":
    main()
