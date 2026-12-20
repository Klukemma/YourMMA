"""A5 on its own: does a fighter's professional record before the fight,
in any promotion, improve the winner model?

PRE-REGISTERED PLAN - written 2026-12-20, after candidate_features.py's
registered run and before this file computed anything.

  Why a second test. candidate_features.py registered seven arms; its one
  run (candidate_features.json) could not run A5 because
  engine/candidate_debut.py returns its paired differences (pre_*_diff)
  beside the r_/b_ columns, which that runner's contract refuses. That was
  a briefing mismatch between the two specifications, not a property of
  the data. This test measures A5 exactly as candidate_features.py would
  have, and nothing else.

  Columns. engine/candidate_debut.py columns(archive), at the bytes this
  file is committed with, restricted to its r_/b_ columns: r_/b_pre_bouts,
  r_/b_pre_winrate, r_/b_pre_finish_rate, r_/b_pre_ko_losses,
  r_/b_pre_days_since and r_/b_pre_known. They pass candidate_features'
  contract_problem() and truncation_check() (2025-01-01) or the test does
  not run. They become features through candidate_features_build.
  contract_matrix with the prefix "a5", as the registered runner does.

  Everything else is candidate_features.py's, unchanged and imported from
  it: the registered input bytes (load_inputs), the frames, the held-out
  fights (2023-2026 walk-forward by year, 2,088 fights, 1,005 priced; the
  run refuses other counts), the shipped recipe (model_compare.
  fit_symmetric / predict_symmetric, model seed 42), the 0.75 blend, the
  bootstrap (event and fighter, the wider kept, 4,000 draws, seed 0) and
  the level: 1 - 0.05/7, the family A5 was registered in.

  Integrity. The baseline is refitted here and must reproduce the
  registered run's baseline (candidate_features_rows.csv.gz, p_baseline)
  to within 1e-5 on every fight; otherwise nothing is scored and the
  result says so.

  Rule, as registered for every arm: A5 ships only if (a) its model-only
  log-loss delta (A5 - baseline) has an upper bound below 0, and (b) its
  blend delta has mean <= 0 and upper bound <= +0.002. One run; the result
  file is never overwritten. Secondary, reported and never a reason to
  ship: by year, debutant fights, five-round fights.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in candidate_debut_test_plan.sha256 and main()
refuses to run if it moves.

  * Registered c36499c, 2026-12-20T11:02:38Z (sha256 d00058761af1...),
    committed and pushed before the run.
  * The run, once, 2026-12-20 (candidate_debut_test.json,
    candidate_debut_test_rows.csv.gz): 2,088 held-out fights, 1,005 priced,
    58 s. A5's twelve r_/b_ columns met the contract and passed the
    truncation check (0 of 7,721 rows before 2025-01-01 differ). The
    baseline reproduced the registered run's to 5.0e-7 at most.
  * A5 FAILS rule (a): its model-only log-loss delta has an interval that
    crosses zero (the point estimate is below zero, the interval's upper
    end above it). Rule (b) passes. VERDICT: ship nothing. The numbers are
    in the result file; engine/README.md carries the table.
  * The secondaries go both ways (2023-2025 below zero, 2026, debutant and
    five-round fights above), every interval crossing zero. A5 was built
    for debutants, and on the 425 debutant fights its point estimate is
    worse than the baseline's.

    python engine/experiments/candidate_debut_test.py
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from experiments import candidate_features as cf  # noqa: E402

PLAN_FILE = Path(__file__).with_name("candidate_debut_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
ROWS_OUT = Path(__file__).with_name("candidate_debut_test_rows.csv.gz")
REGISTERED_ROWS = Path(__file__).with_name("candidate_features_rows.csv.gz")
BASELINE_TOLERANCE = 1e-5


def plan_sha256():
    return cf.plan_sha256(__doc__)


def check_plan(path=PLAN_FILE):
    """Register the plan's hash the first time; refuse to run if it has
    moved since."""
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(
                f"the pre-registered plan has changed since it was registered "
                f"({stored['registered_at']}): {stored['sha256'][:12]} -> {current[:12]}. "
                f"Restore the plan, or register a new experiment under a new name.")
        return stored
    stored = {"sha256": current,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of candidate_debut_test plan_text(), written before the "
                      "run; main() refuses to run if the section changes"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def source_hashes():
    """sha256 of the code and record files A5's columns are built from."""
    import candidate_debut
    files = {"engine/candidate_debut.py": ENGINE / "candidate_debut.py",
             "ufc_records": Path(candidate_debut.UFC_RECORDS),
             "contender_records": Path(candidate_debut.CONTENDER_RECORDS)}
    return {k: cf.sha256_bytes(v.read_bytes()) for k, v in files.items()}


def a5_pairs(archive):
    """candidate_debut.columns() without its paired differences: the
    contract's r_/b_ pairs only."""
    import candidate_debut
    cols = candidate_debut.columns(archive)
    return cols[[c for c in cols.columns if c.startswith(("r_", "b_"))]]


def run():
    import tempfile
    import time
    from experiments import model_compare as mc
    t_all = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        inputs = cf.load_inputs(tmp)
        raw = inputs["raw"]
        sources = source_hashes()
        cols = a5_pairs(raw.copy())
        problem = cf.contract_problem(cols, raw)
        if problem:
            raise SystemExit(f"A5 contract not met: {problem}")
        cols = cols.apply(pd.to_numeric, errors="coerce").astype(float)
        trunc = cf.truncation_check(a5_pairs, raw, cols)
        if not trunc["ok"]:
            raise SystemExit(f"A5 is not point in time: {trunc}")
        print(f"  A5 columns {list(cols.columns)}; truncation ok", flush=True)
        frame = cf.frames(raw, {"A5": cols})
        arm_cols, _ = cf.arm_columns(frame, {"A5": "run"})
        arm_cols = {k: v for k, v in arm_cols.items() if k in ("baseline", "A5")}
        rows = cf.held_out(frame, inputs["odds_path"])
        priced = int(np.isfinite(rows["p_market"]).sum())
        if len(rows) != cf.HELD_OUT_FIGHTS or priced != cf.PRICED_FIGHTS:
            raise SystemExit(f"held out {len(rows)} fights, {priced} priced; registered "
                             f"{cf.HELD_OUT_FIGHTS} and {cf.PRICED_FIGHTS}")
        log, preds = [], {}
        for arm, c in arm_cols.items():
            print(f"\n  {arm}: {len(c)} features", flush=True)
            preds[arm] = cf.predict(frame, c, frame["y"], fitter=mc.fit_symmetric,
                                    predictor=mc.predict_symmetric, verbose=True, log=log,
                                    arm=arm, train_tail=None, years=cf.HELD_OUT_YEARS)
    base = preds["baseline"]
    if not np.array_equal(preds["A5"]["fight_id"].astype(str).to_numpy(),
                          base["fight_id"].astype(str).to_numpy()):
        raise RuntimeError("A5 was not scored on the baseline's fights")
    scored = base[["fight_id", "date", "year", "event", "red", "blue", "red_prior_bouts",
                   "blue_prior_bouts", "y", "train_rows"]].copy()
    scored["fight_id"] = scored["fight_id"].astype(str)
    scored = scored.merge(rows[["fight_id", "p_market", "is_5rnd"]], on="fight_id",
                          how="left", validate="one_to_one")
    for arm, out in preds.items():
        scored[f"p_{arm}"] = out["p_model"].to_numpy(float)

    registered = pd.read_csv(REGISTERED_ROWS, dtype={"fight_id": str})
    merged = scored[["fight_id", "p_baseline"]].merge(
        registered[["fight_id", "p_baseline"]], on="fight_id", suffixes=("", "_registered"),
        how="left", validate="one_to_one")
    gap = float(np.nanmax(np.abs(merged["p_baseline"] - merged["p_baseline_registered"])))
    reproduced = bool(merged["p_baseline_registered"].notna().all() and gap <= BASELINE_TOLERANCE)
    result = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": {k: {"path": v[0], "sha256": v[1], "commit": v[2],
                       "read_from": inputs["sources"][k]} for k, v in cf.INPUTS.items()},
        "a5_sources": sources,
        "a5_columns": list(cols.columns),
        "truncation": trunc,
        "coverage": {c: float(cols[c].notna().mean()) for c in cols.columns},
        "held_out": {"fights": int(len(scored)),
                     "priced": int(np.isfinite(scored["p_market"]).sum())},
        "baseline_reproduced": {"ok": reproduced, "max_abs_gap": gap,
                                "tolerance": BASELINE_TOLERANCE},
        "alpha": cf.ALPHA, "draws": cf.DRAWS, "blend_margin": cf.BLEND_MARGIN,
        "fits": log, "seconds": round(time.time() - t_all, 1),
    }
    if not reproduced:
        result["verdict"] = {"ship": None, "reason": "baseline did not reproduce; not scored"}
        return result, scored
    model = cf.compare(scored, "A5")
    blended = cf.compare_blend(scored, "A5")
    rule = cf.passes(model, blended)
    result["result"] = {"model": model, "blend": blended, "rule": rule,
                        "secondary": cf.secondaries(scored, "A5")}
    result["verdict"] = {"ship": "A5" if rule["pass"] else None}
    return result, scored


def main(argv=None):
    argparse.ArgumentParser(description="A5 on its own, pre-registered").parse_args(argv)
    for path in (OUT, ROWS_OUT):
        if path.exists():
            print(f"{path.name} already holds the registered run's result; nothing run.")
            return 1
    registered = check_plan()
    print(f"plan sha256 {registered['sha256'][:12]} registered {registered['registered_at']}")
    result, scored = run()
    result["plan_sha256"] = registered["sha256"]
    result["plan_registered_at"] = registered["registered_at"]
    result["plan"] = cf.plan_text(__doc__)
    if result["a5_sources"] != source_hashes():
        raise SystemExit("A5's code or records changed during the run; nothing written")
    for path in (OUT, ROWS_OUT):
        if path.exists():
            raise SystemExit(f"{path.name} appeared during the run; not overwritten")
    scored.to_csv(ROWS_OUT, index=False, float_format="%.6f", compression="gzip")
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"\n  baseline reproduced: {result['baseline_reproduced']}")
    if "result" in result:
        m = result["result"]["model"]["delta"]["log_loss"]
        b = result["result"]["blend"]["delta"]["log_loss"]
        r = result["result"]["rule"]
        print(f"  A5 model delta {m['mean']:+.4f} [{m['low']:+.4f}, {m['high']:+.4f}]  "
              f"blend delta {b['mean']:+.4f} [{b['low']:+.4f}, {b['high']:+.4f}]  "
              f"a={'pass' if r['a'] else 'fail'} b={'pass' if r['b'] else 'fail'}")
    print(f"\nVERDICT: ship {result['verdict'].get('ship') or 'nothing'}")
    print(f"wrote {OUT.name} and {ROWS_OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
