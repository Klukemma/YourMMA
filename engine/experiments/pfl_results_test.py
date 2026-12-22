"""PFL (P1-01): does the results model pick PFL fights better than a coin?
One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-22, before this file computed any
score of any prediction on a PFL bout taken alone.

  The question. The owner asked for PFL predictions beside the UFC's. The
  UFC model reads UFCStats (strikes, takedowns, control), which exists for
  no other promotion. What exists for PFL fighters is their results - who
  beat whom, how, when - in every promotion on Wikipedia's event pages
  (engine/data/world_bouts.csv.gz). world_model.py is the model built on
  them: an Elo rating plus record features, a logistic regression fitted
  walk-forward by year. Does it pick PFL bouts better than a coin?

  What was seen before. world_model --evaluate reports all non-UFC bouts
  pooled (12,598 bouts, log loss 0.664 against the coin's 0.693, accuracy
  58.7%) - PFL bouts are among them, never scored apart. Nothing below was
  tuned: the model, its features and its fitting are world_model's as they
  stand at registration.

  The predictions. world_model.load() -> results_only() (bouts from event
  and results pages only: fighters' own record tables leak the future) ->
  build() -> walk_forward() (each year from a model fitted on the years
  before it; first year 2012, at least 2000 training rows). Columns used:
  p_model (the model's chance that fighter "a" wins), p_elo (Elo's), y.

  The rows. Decided bouts (a winner; draws and no contests give no row) of
  PFL events: events whose rows in world_bouts.csv.gz carry the promotion
  "Professional Fighters League". JUDGED: dated 2021-01-01 to 2026-12-22.
  DEV: 2018-2019 (the dry run's power estimate reads these and nothing
  later). 2017 and 2020 (no PFL season) are not used. The file's PFL bouts
  end on 2026-08-22: later 2026 events are not yet harvested and are not
  judged.

  The measure. Per bout d = log loss of p_model minus ln 2 (the coin's).
  Mean d over the judged bouts, its standard error clustered by event -
  its name and date together, since names repeat across seasons ("PFL 1")
  - with the G/(G-1) correction.

  The rule. PASS only if the judged mean d has a two-sided 95% interval
  (z = 1.959964, event-clustered) entirely below 0.

  What ships either way (the app's text is built from the result file):
    PASS  the PFL card shows the model's chance and pick for each bout,
          with this file's record beside it (bouts, accuracy, log loss
          against the coin's, its interval), and says it was never
          measured against betting prices: there is no PFL price history
          on file.
    FAIL  the PFL card shows each bout with both fighters' records and
          ratings, no chance and no pick, and says the results model did
          not beat a coin on PFL bouts.

  Secondary, reported and never a reason to pass: Elo alone's d; the
  model minus Elo per bout (clustered interval); accuracy of each; by
  year; calibration in bands of the favourite's chance (50-60, 60-70,
  70-80, 80+), the favourite's win rate and count in each; the picks at
  65% or more; the share of judged bouts where a fighter has no earlier
  bout in the file (exp_min = 0) and d on those bouts and the rest.

  Smallest detectable effect (G1-03: from --dry-run, which reads the
  DEV bouts' outcomes and no judged one. The DEV bouts' per-bout d gives
  the standard deviation and the design effect of clustering by event;
  scaled to the judged span's bout and event counts (counted without
  outcomes), the predicted standard error and, at 80% power (z 0.841621)
  and the two-sided z, the smallest detectable mean d):
    0.0230 log loss per bout (predicted SE 0.0082), on 969 judged bouts
    in 93 events; DEV: 215 bouts in 21 events, d's SD 0.315, design
    effect 0.66.
  For scale: 0.023 is about the gap between a coin and a model whose
  favourites are rightly priced near 60% each; the pooled non-UFC figure
  above is 0.029. A fail smaller than this is not evidence that the model
  knows nothing about PFL fights.
  The kind "PFL log loss vs coin" has fewer than 3 past effects
  (scripts/registered/registry.json): no yardstick to compare with.

  One run; the result file is never overwritten. The plan's text and the
  input file are hashed into pfl_results_test_plan.sha256 at registration,
  and main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in pfl_results_test_plan.sha256 and main() refuses
to run if it moves.

  Run once, 2026-12-22 (plan sha256 b0cea2fe883e, registered at c6bf014).
  Result in pfl_results_test.json. PASS.
    969 judged PFL bouts in 93 events (2021-01 to 2026-08-22, the last
    PFL bout on file). Log loss 0.640 against the coin's 0.693: mean d
    -0.053, interval -0.074 to -0.033. Accuracy 64.0%.
  Secondary: Elo alone 0.654 (accuracy 63.4%); the model beat it by 0.014
  per bout (-0.025 to -0.003). Every year 2021-2026 under the coin (0.596
  to 0.652). Favourites at 65% or more won 73.2% of 313 bouts. By band:
  50-60% priced 0.54, won 0.54 (489); 60-70% priced 0.65, won 0.75 (303);
  70-80% priced 0.74, won 0.74 (132); 80%+ priced 0.84, won 0.71 (45). A
  third of judged bouts had a fighter with no earlier bout on file; d was
  -0.039 on those and -0.061 on the rest.
  What ships, as the plan says: the PFL card's chances and picks with this
  record beside them, and that it was never measured against prices.

    python engine/experiments/pfl_results_test.py [--dry-run | --register]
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
import world_model as wm  # noqa: E402

PLAN_FILE = Path(__file__).with_name("pfl_results_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
PFL = "Professional Fighters League"
JUDGED = (pd.Timestamp("2021-01-01"), pd.Timestamp("2026-12-22"))
DEV = (pd.Timestamp("2018-01-01"), pd.Timestamp("2019-12-31"))
Z = 1.959964
POWER_Z = 0.841621
LN2 = math.log(2)
BANDS = ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01))
INPUTS = {"world_bouts": wm.BOUTS}


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in INPUTS.items()}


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
              "note": "sha256 of pfl_results_test plan_text() and of its input file, written "
                      "before the run; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def pfl_events(frame):
    return set(frame.loc[frame["promotion"].astype(str) == PFL, "event"].astype(str))


def predictions():
    frame = wm.results_only(wm.load())
    rows, _ = wm.build(frame)
    rows = wm.walk_forward(rows)
    rows["pfl"] = rows["event"].astype(str).isin(pfl_events(frame))
    return rows


def _loss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def clustered(d, groups):
    d = np.asarray(d, float)
    g = pd.Series(d - d.mean()).groupby(np.asarray(groups)).sum().to_numpy()
    G, n = len(g), len(d)
    se = math.sqrt((g ** 2).sum() * G / (G - 1)) / n if G > 1 else float("nan")
    return float(d.mean()), se, G


def span(rows, lo, hi):
    part = rows[rows["pfl"] & rows["date"].between(lo, hi) & rows["p_model"].notna()]
    return part.assign(cluster=part["event"].astype(str) + "|" + part["date"].dt.strftime("%Y-%m-%d"))


def dry_run(rows):
    dev = span(rows, *DEV)
    d = _loss(dev["p_model"], dev["y"].to_numpy()) - LN2
    _, se_c, _ = clustered(d, dev["cluster"])
    naive = d.std(ddof=1) / math.sqrt(len(d))
    deff = (se_c / naive) ** 2
    judged = span(rows, *JUDGED)                                      # counted, no outcome read
    n, g = len(judged), judged["cluster"].nunique()
    se = d.std(ddof=1) * math.sqrt(deff / n)
    return {"dev_bouts": int(len(d)), "dev_events": int(dev["cluster"].nunique()), "dev_sd": float(d.std(ddof=1)),
            "design_effect": float(deff), "judged_bouts": int(n), "judged_events": int(g),
            "predicted_se": float(se), "smallest_detectable": float((Z + POWER_Z) * se)}


def judge(rows):
    j = span(rows, *JUDGED)
    y = j["y"].to_numpy()
    dm = _loss(j["p_model"], y) - LN2
    de = _loss(j["p_elo"], y) - LN2
    mean, se, G = clustered(dm, j["cluster"])
    out = {"bouts": int(len(j)), "events": int(G), "mean_d": mean, "se": se,
           "lo": mean - Z * se, "hi": mean + Z * se,
           "log_loss_model": float(_loss(j["p_model"], y).mean()), "log_loss_coin": LN2,
           "accuracy_model": float(((j["p_model"] > 0.5) == (y == 1)).mean())}
    out["pass"] = bool(out["hi"] < 0)
    e_mean, e_se, _ = clustered(de, j["cluster"])
    diff_mean, diff_se, _ = clustered(dm - de, j["cluster"])
    out["elo"] = {"mean_d": e_mean, "lo": e_mean - Z * e_se, "hi": e_mean + Z * e_se,
                  "log_loss": float(_loss(j["p_elo"], y).mean()),
                  "accuracy": float(((j["p_elo"] > 0.5) == (y == 1)).mean())}
    out["model_minus_elo"] = {"mean": diff_mean, "lo": diff_mean - Z * diff_se, "hi": diff_mean + Z * diff_se}
    by_year = []
    for yr, part in j.groupby(j["date"].dt.year):
        yy = part["y"].to_numpy()
        by_year.append({"year": int(yr), "bouts": int(len(part)),
                        "log_loss": float(_loss(part["p_model"], yy).mean()),
                        "accuracy": float(((part["p_model"] > 0.5) == (yy == 1)).mean())})
    out["by_year"] = by_year
    fav = np.maximum(j["p_model"], 1 - j["p_model"]).to_numpy()
    fav_won = np.where(j["p_model"] >= 0.5, y == 1, y == 0)
    out["calibration"] = [{"band": f"{lo:.0%}-{min(hi, 1):.0%}", "bouts": int(m.sum()),
                           "mean_chance": float(fav[m].mean()) if m.any() else None,
                           "favourite_won": float(fav_won[m].mean()) if m.any() else None}
                          for lo, hi in BANDS for m in [(fav >= lo) & (fav < hi)]]
    strong = fav >= 0.65
    out["picks_65"] = {"bouts": int(strong.sum()), "won": float(fav_won[strong].mean()) if strong.any() else None}
    new = (j["exp_min"] == 0).to_numpy()
    out["unknown_fighter"] = {"share": float(new.mean()),
                              "mean_d_new": float(dm[new].mean()) if new.any() else None,
                              "mean_d_rest": float(dm[~new].mean()) if (~new).any() else None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power estimate only; reads DEV outcomes only")
    ap.add_argument("--register", action="store_true", help="hash the plan and input (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    t0 = time.time()
    rows = predictions()
    if a.dry_run:
        print(json.dumps(dry_run(rows), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "z": Z,
              "judged": [str(JUDGED[0].date()), str(JUDGED[1].date())],
              "last_pfl_bout_on_file": str(rows.loc[rows["pfl"], "date"].max().date())}
    result.update(judge(rows))
    result["verdict"] = "PASS" if result["pass"] else "FAIL"
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"], round(result["mean_d"], 4), round(result["lo"], 4), round(result["hi"], 4))


if __name__ == "__main__":
    main()
