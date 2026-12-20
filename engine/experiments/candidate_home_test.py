"""A6 on its own: does fighting in one's home country, and the time zones
crossed to the event, improve the winner model?

PRE-REGISTERED PLAN - written 2026-12-20, after the home bases were re-read
and before this file computed anything that reads a fight's outcome.

  Why a separate test. candidate_features.py registered seven arms; its one
  run recorded A6 as blocked, because fighter_profile read the infobox key
  `fightingoutof` and only 9 of 2,664 profiles held a home base. The key
  was fixed (PR 58) and refresh_profiles.py re-read every profile's
  `fighting_out_of` from its article (PROFILES_COMMIT below). This test
  measures A6 exactly as candidate_features.py would have, and nothing else.

  CAVEAT - NOT POINT IN TIME. A home base is what the article said on the
  read date (fighting_out_of_read), not at the fight: a fighter who moved
  is credited with today's base for every past fight. The event's place is
  the archive's own location, known before the fight. So a pass here does
  NOT ship A6. A pass makes A6 a candidate for a confirmation test on
  fights dated after the read date, where the home base was read before
  the fight; only that test can ship it. A fail ships nothing.

  Columns. engine/candidate_home.py columns(archive, profiles), at the bytes
  this file is committed with, on the profiles file pinned below
  (PROFILES_PATH at PROFILES_COMMIT, sha256 PROFILES_SHA256), restricted to
  its r_/b_ columns: r_/b_home, r_/b_home_known, r_/b_tz and r_/b_tz_known.
  They must pass candidate_features' contract_problem() and
  truncation_check() (2025-01-01), and the module's own coverage rule
  (both corners' home known on at least 50% of fights since 2015, measured
  by candidate_home.blocked_reason on the registered archive), or the test
  does not run and the result says why. They become features through
  candidate_features_build.contract_matrix with the prefix "a6", as the
  registered runner does.

  Everything else is candidate_features.py's, unchanged and imported from
  it: the registered input bytes (load_inputs), the frames, the held-out
  fights (2023-2026 walk-forward by year, 2,088 fights, 1,005 priced; the
  run refuses other counts), the shipped recipe (model_compare.
  fit_symmetric / predict_symmetric, model seed 42), the 0.75 blend, the
  bootstrap (event and fighter, the wider kept, 4,000 draws, seed 0) and
  the level: 1 - 0.05/7, the family A6 was registered in.

  Integrity. The baseline is refitted here and must reproduce the
  registered run's baseline (candidate_features_rows.csv.gz, p_baseline)
  to within 1e-5 on every fight; otherwise nothing is scored and the
  result says so.

  Rule, as registered for every arm: A6 passes only if (a) its model-only
  log-loss delta (A6 - baseline) has an upper bound below 0, and (b) its
  blend delta has mean <= 0 and upper bound <= +0.002. One run; the result
  file is never overwritten. Secondary, reported and never a reason to
  pass: by year, debutant fights, five-round fights, and the fights where
  either corner is at home.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in candidate_home_test_plan.sha256 and main()
refuses to run if it moves.

  * Registered 03fb67f, 2026-12-20T16:03:49Z (sha256 f751fbe66fd2...),
    committed and pushed before the run. The coverage was measured before
    registration (it reads no outcome): both corners' home known on 61.43%
    of fights since 2015.
  * The run, once, 2026-12-20 (candidate_home_test.json,
    candidate_home_test_rows.csv.gz): 2,088 held-out fights, 1,005 priced,
    49 s. A6's eight r_/b_ columns met the contract and passed the
    truncation check (0 of 7,721 rows before 2025-01-01 differ). The
    baseline reproduced the registered run's to 5.0e-7 at most.
  * A6 FAILS rule (a): its model-only log-loss interval crosses zero, its
    upper end just above it. Rule (b) passes, and the blend interval lies
    wholly below zero. VERDICT: nothing passes, nothing ships, and by the
    plan no confirmation test follows.
  * Read with the caveat, the secondaries point at the home base rather
    than at home advantage. The model-only gain is largest in 2023-2024,
    smaller in 2025, and reversed in 2026, the year nearest the read date,
    where the blend gain is also gone. A real home effect has no reason to
    fade toward the day the article was read; a home base that encodes
    where a fighter's career took them afterwards does. This is an
    observation, not a test. A clean test is prospective: fights after the
    read date, registered separately.

    python engine/experiments/candidate_home_test.py
"""

import argparse
import gzip
import io
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
REPO = ENGINE.parent
sys.path.insert(0, str(ENGINE))

from experiments import candidate_features as cf  # noqa: E402

PLAN_FILE = Path(__file__).with_name("candidate_home_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
ROWS_OUT = Path(__file__).with_name("candidate_home_test_rows.csv.gz")
REGISTERED_ROWS = Path(__file__).with_name("candidate_features_rows.csv.gz")
BASELINE_TOLERANCE = 1e-5

PROFILES_PATH = "engine/data/fighter_profiles.jsonl.gz"
PROFILES_COMMIT = "a72bdcf33f91b617e4c6bbc75785336724f462ce"
PROFILES_SHA256 = "286cabf6c7c345d70d3aaa6dce203181a538a52ef9e15143e0fb2b59f66ebec9"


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
              "note": "sha256 of candidate_home_test plan_text(), written before the "
                      "run; main() refuses to run if the section changes"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def profiles_bytes(repo=REPO):
    """The pinned profiles: the working copy when it hashes to
    PROFILES_SHA256, else the blob at PROFILES_COMMIT. Refuses anything else."""
    try:
        data = (repo / PROFILES_PATH).read_bytes()
    except OSError:
        data = b""
    if cf.sha256_bytes(data) == PROFILES_SHA256:
        return data, "working copy"
    git = subprocess.run(["git", "-C", str(repo), "show", f"{PROFILES_COMMIT}:{PROFILES_PATH}"],
                         capture_output=True)
    if git.returncode == 0 and cf.sha256_bytes(git.stdout) == PROFILES_SHA256:
        return git.stdout, f"git {PROFILES_COMMIT[:12]}"
    raise SystemExit(f"{PROFILES_PATH} is not the pinned file (sha256 {PROFILES_SHA256[:12]})")


def load_profiles(data):
    with gzip.open(io.BytesIO(data), "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def a6_pairs(archive, profiles):
    """candidate_home.columns() without its paired differences: the
    contract's r_/b_ pairs only."""
    import candidate_home
    cols = candidate_home.columns(archive, profiles)
    return cols[[c for c in cols.columns if c.startswith(("r_", "b_"))]]


def at_home(rows, cols, raw):
    """Held-out rows where either corner's home is known and equal to the
    event's country."""
    ids = raw["fight_id"].astype(str).to_numpy()
    home = pd.DataFrame({"fight_id": ids,
                         "any_home": ((cols["r_home"] == 1) | (cols["b_home"] == 1)).to_numpy()})
    merged = rows[["fight_id"]].merge(home, on="fight_id", how="left", validate="one_to_one")
    return merged["any_home"].fillna(False).to_numpy(bool)


def run():
    import candidate_home
    from experiments import model_compare as mc
    t_all = time.time()
    data, p_src = profiles_bytes()
    profiles = load_profiles(data)
    with tempfile.TemporaryDirectory() as tmp:
        inputs = cf.load_inputs(tmp)
        raw = inputs["raw"]
        source = cf.sha256_bytes((ENGINE / "candidate_home.py").read_bytes())
        full = candidate_home.columns(raw.copy(), profiles)
        blocked = candidate_home.blocked_reason(raw, profiles, full)
        cov = candidate_home.coverage(raw, full)
        cols = full[[c for c in full.columns if c.startswith(("r_", "b_"))]]
        result = {
            "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "inputs": {k: {"path": v[0], "sha256": v[1], "commit": v[2],
                           "read_from": inputs["sources"][k]} for k, v in cf.INPUTS.items()},
            "profiles": {"path": PROFILES_PATH, "sha256": PROFILES_SHA256,
                         "commit": PROFILES_COMMIT, "read_from": p_src,
                         "rows": len(profiles),
                         "with_home": sum(1 for p in profiles if p.get("fighting_out_of"))},
            "a6_source_sha256": source,
            "a6_columns": list(cols.columns),
            "coverage_since_2015": cov,
            "blocked": blocked,
            "caveat": candidate_home.CAVEAT,
        }
        if blocked:
            result["verdict"] = {"ship": None, "reason": f"blocked: {blocked}"}
            return result, None
        problem = cf.contract_problem(cols, raw)
        if problem:
            raise SystemExit(f"A6 contract not met: {problem}")
        cols = cols.apply(pd.to_numeric, errors="coerce").astype(float)
        trunc = cf.truncation_check(lambda a: a6_pairs(a, profiles), raw, cols)
        result["truncation"] = trunc
        if not trunc["ok"]:
            raise SystemExit(f"A6 is not point in time in the archive: {trunc}")
        print(f"  A6 columns {list(cols.columns)}; truncation ok; coverage {cov}", flush=True)
        frame = cf.frames(raw, {"A6": cols})
        arm_cols, _ = cf.arm_columns(frame, {"A6": "run"})
        arm_cols = {k: v for k, v in arm_cols.items() if k in ("baseline", "A6")}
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
    if not np.array_equal(preds["A6"]["fight_id"].astype(str).to_numpy(),
                          base["fight_id"].astype(str).to_numpy()):
        raise RuntimeError("A6 was not scored on the baseline's fights")
    scored = base[["fight_id", "date", "year", "event", "red", "blue", "red_prior_bouts",
                   "blue_prior_bouts", "y", "train_rows"]].copy()
    scored["fight_id"] = scored["fight_id"].astype(str)
    scored = scored.merge(rows[["fight_id", "p_market", "is_5rnd"]], on="fight_id",
                          how="left", validate="one_to_one")
    for arm, out in preds.items():
        scored[f"p_{arm}"] = out["p_model"].to_numpy(float)
    scored["any_home"] = at_home(scored, cols, raw).astype(int)

    registered = pd.read_csv(REGISTERED_ROWS, dtype={"fight_id": str})
    merged = scored[["fight_id", "p_baseline"]].merge(
        registered[["fight_id", "p_baseline"]], on="fight_id", suffixes=("", "_registered"),
        how="left", validate="one_to_one")
    gap = float(np.nanmax(np.abs(merged["p_baseline"] - merged["p_baseline_registered"])))
    reproduced = bool(merged["p_baseline_registered"].notna().all() and gap <= BASELINE_TOLERANCE)
    result.update({
        "held_out": {"fights": int(len(scored)),
                     "priced": int(np.isfinite(scored["p_market"]).sum()),
                     "any_corner_at_home": int(scored["any_home"].sum())},
        "baseline_reproduced": {"ok": reproduced, "max_abs_gap": gap,
                                "tolerance": BASELINE_TOLERANCE},
        "alpha": cf.ALPHA, "draws": cf.DRAWS, "blend_margin": cf.BLEND_MARGIN,
        "fits": log, "seconds": round(time.time() - t_all, 1),
    })
    if not reproduced:
        result["verdict"] = {"ship": None, "reason": "baseline did not reproduce; not scored"}
        return result, scored
    model = cf.compare(scored, "A6")
    blended = cf.compare_blend(scored, "A6")
    rule = cf.passes(model, blended)
    secondary = cf.secondaries(scored, "A6")
    home = (scored["any_home"] == 1).to_numpy()
    secondary["any_corner_at_home"] = {
        "fights": int(home.sum()),
        "model": cf.compare(scored, "A6", home) if scored.loc[home, "event"].nunique() >= 2 else None,
        "blend": cf.compare_blend(scored, "A6", home)}
    result["result"] = {"model": model, "blend": blended, "rule": rule, "secondary": secondary}
    result["verdict"] = {
        "ship": None,
        "passed": bool(rule["pass"]),
        "next": ("confirm on fights after the read date before shipping" if rule["pass"]
                 else "nothing")}
    return result, scored


def main(argv=None):
    argparse.ArgumentParser(description="A6 on its own, pre-registered").parse_args(argv)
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
    if result["a6_source_sha256"] != cf.sha256_bytes((ENGINE / "candidate_home.py").read_bytes()):
        raise SystemExit("candidate_home.py changed during the run; nothing written")
    for path in (OUT, ROWS_OUT):
        if path.exists():
            raise SystemExit(f"{path.name} appeared during the run; not overwritten")
    if scored is not None:
        scored.to_csv(ROWS_OUT, index=False, float_format="%.6f", compression="gzip")
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    if result.get("blocked"):
        print(f"\n  BLOCKED: {result['blocked']}")
    if "baseline_reproduced" in result:
        print(f"\n  baseline reproduced: {result['baseline_reproduced']}")
    if "result" in result:
        m = result["result"]["model"]["delta"]["log_loss"]
        b = result["result"]["blend"]["delta"]["log_loss"]
        r = result["result"]["rule"]
        print(f"  A6 model delta {m['mean']:+.4f} [{m['low']:+.4f}, {m['high']:+.4f}]  "
              f"blend delta {b['mean']:+.4f} [{b['low']:+.4f}, {b['high']:+.4f}]  "
              f"a={'pass' if r['a'] else 'fail'} b={'pass' if r['b'] else 'fail'}")
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    print(f"wrote {OUT.name}" + (f" and {ROWS_OUT.name}" if scored is not None else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
