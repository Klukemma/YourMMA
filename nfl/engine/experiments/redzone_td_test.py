"""Red-zone and goal-to-go usage in the touchdown model: one pre-registered
test, run once.

PRE-REGISTERED PLAN - written 2026-12-20, before this file computed anything
that reads a touchdown on any candidate's rows.

  The question. Does a player's share of his team's carries and targets
  near the goal line, added to the shipped touchdown model, predict who
  scores better than the shipped model alone?

  The candidates, both built by experiments/coach_td.py (bytes as committed
  with this file, its CHOSEN parameters), family of two:
    R1 player_rz  nfl_td.FEATURES + coach_td.PLAYER_RZ_FEATURES: the player's
                  own weighted red-zone and goal-to-go carry and target shares
                  (ew_rz_car_share, ew_rz_tgt_share, ew_gtg_car_share,
                  ew_gtg_tgt_share) and xtd_rz, log_xtd_rz. No coach in it.
    R2 coach      nfl_td.FEATURES + coach_td.COACH_FEATURES: the coach's
                  matchup split and position lifts, the candidate coach_td
                  chose on 2014-2019.
  The baseline is nfl_td.FEATURES with nfl_td's learner (StandardScaler +
  logistic, C = nfl_td.LOGISTIC_C): the shipped model. It is refitted here
  and must equal nfl_td.walk_forward's "logistic" column on every scored row
  to 1e-6, or nothing is scored.

  What has been seen. Both candidates were shaped and chosen on 2014-2019.
  A judging run (not committed, its numbers not on file) opened 2020-2025
  once for R2 and reported a small gain; whether it scored R1 there is not
  recorded. So 2020-2025 is NOT blind, and its direction for R2 is known.
  The 2026 season has never been scored for either candidate, and it is the
  test's guard.

  The rows. nfl_td's rows (one per player-game with an offensive snap),
  labelled (a box score on file), seasons 2020-2026, kickoff before
  2026-12-20T00:00Z, every season predicted by a fit on 2013 to the season
  before (coach_td.walk_forward). The input files are hashed into
  redzone_td_test_plan.sha256 at registration and main() refuses to run if
  any has moved.

  The measure. Per player-game log loss, candidate minus baseline, its mean
  and its standard error clustered by game (coach_td.paired: the players of
  a game share its score).

  The rule, for each candidate. It passes only if BOTH:
    (a) pooled 2020-2026: mean + z x SE(game) < 0, z = 2.2414, the two-sided
        1 - 0.05/2 normal quantile (the family of two);
    (b) 2026 alone (untouched): mean <= 0.
  If both pass, the one with the lower pooled mean ships; if one passes, it
  ships; if neither, nothing ships. Shipping means a separate change that
  adds its features to nfl_td live, checked to reproduce this test's
  features on the same rows; this test changes nothing live.

  Secondary, reported and never a reason to ship: each season's mean, by
  position, and each team-game's top three (scored rate) for baseline and
  candidate.

  One run. The result files are never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in redzone_td_test_plan.sha256 and main() refuses to
run if it moves.

  * Registered d2ccf08, 2026-12-20T16:38:43Z (sha256 7899f6b38a74...),
    committed and pushed before the run.
  * The run, once, 2026-12-20 (redzone_td_test.json): 46,350 player-games in
    1,903 games, 2020-2026 (5,125 of them in 2026). The baseline equalled the
    shipped model on every row (gap 0.0).
  * BOTH candidates pass. Log loss per player-game, candidate minus baseline
    (0.39445): player_rz -0.00014 pooled (bound -0.000003), 2026 -0.00038;
    coach -0.00035 pooled (SE 0.00013, bound -0.00006), 2026 -0.00050.
    VERDICT: coach ships, the lower pooled mean.
  * The gain is small: about 0.1% of the log loss. Each team-game's top
    three scored 35.2% of the time against 35.0%. It is largest for running
    backs, quarterbacks and fullbacks and nil for receivers, as a goal-line
    coach effect should be. One season of seven (2025) was worse.
  * Shipping is a separate change (nfl_td live), as the plan says.

    python nfl/engine/experiments/redzone_td_test.py
"""

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "experiments"))

import coach_td as ct     # noqa: E402
import nfl_approach as na  # noqa: E402
import nfl_data as nd     # noqa: E402
import nfl_td as td       # noqa: E402

PLAN_FILE = Path(__file__).with_name("redzone_td_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
CANDIDATES = ("player_rz", "coach")
POOLED = (2020, 2026)
UNTOUCHED = 2026
CUT = pd.Timestamp("2026-12-20T00:00:00Z")
Z = 2.2414
BASE_TOLERANCE = 1e-6
INPUTS = {
    "games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
    "player_ids": nd.PLAYER_IDS, "approach": na.APPROACH, "approach_players": na.PLAYERS,
}


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in INPUTS.items()}


def check_plan(path=PLAN_FILE):
    """Register the plan and the inputs' hashes the first time; refuse to
    run if either has moved since."""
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
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of redzone_td_test plan_text() and of its input files, written "
                      "before the run; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def kickoff_utc(frame):
    k = pd.to_datetime(frame["kickoff"], utc=True, errors="coerce")
    return k


def rule(pooled, season):
    upper = pooled["diff"] + Z * pooled["se_game"]
    a, b = bool(upper < 0), bool(season["diff"] <= 0)
    return {"pooled_upper": float(upper), "a": a, "b": b, "pass": a and b}


def choose(results):
    passed = [c for c in CANDIDATES if results[c]["rule"]["pass"]]
    ship = min(passed, key=lambda c: results[c]["pooled"]["diff"]) if passed else None
    return {"ship": ship, "passed": passed}


def run():
    t0 = time.time()
    games, lines, approach, players = ct.load_inputs()
    base = td.build_base(games, lines)   # nfl_td.FEATURES' frame when this ran
    f = ct.build(games, lines, approach, players, ct.CHOSEN, base=base)
    preds = ct.walk_forward(f, ["base", *CANDIDATES], start=POOLED[0], end=POOLED[1])
    shipped = td.walk_forward(base, start=POOLED[0], end=POOLED[1], kinds=("logistic",))
    kick = kickoff_utc(f)
    sel = (td.labelled(f) & f["season"].between(*POOLED) & (kick < CUT)
           & preds[["base", *CANDIDATES]].notna().all(axis=1)).to_numpy()

    # the baseline is the shipped model, row for row
    key = ["game_id", "gsis_id"]
    check = f.loc[sel, key].assign(p=preds.loc[sel, "base"].to_numpy())
    ship_rows = base[key].assign(q=shipped["logistic"].to_numpy())
    m = check.merge(ship_rows, on=key, how="left", validate="one_to_one")
    gap = float(np.nanmax(np.abs(m["p"] - m["q"])))
    reproduced = bool(m["q"].notna().all() and gap <= BASE_TOLERANCE)
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "rows": int(sel.sum()), "games": int(f.loc[sel, "game_id"].nunique()),
              "by_season_rows": {int(s): int(n) for s, n in f.loc[sel, "season"].value_counts().sort_index().items()},
              "baseline_reproduced": {"ok": reproduced, "max_abs_gap": gap, "tolerance": BASE_TOLERANCE},
              "z": Z, "cut": str(CUT), "params": ct.CHOSEN.__dict__,
              "candidate_features": {"player_rz": ct.PLAYER_RZ_FEATURES, "coach": ct.COACH_FEATURES}}
    if not reproduced:
        result["verdict"] = {"ship": None, "reason": "baseline did not reproduce the shipped model"}
        return result
    pb = preds["base"].to_numpy(float)
    season = f["season"].to_numpy()
    pos = f["position"].to_numpy()
    rows = f[sel]
    results = {}
    for c in CANDIDATES:
        pc = preds[c].to_numpy(float)
        pooled = ct.paired(f, pc, pb, sel)
        s26 = ct.paired(f, pc, pb, sel & (season == UNTOUCHED))
        results[c] = {
            "pooled": pooled, "untouched_2026": s26, "rule": rule(pooled, s26),
            "by_season": {int(s): ct.paired(f, pc, pb, sel & (season == s))["diff"]
                          for s in range(POOLED[0], POOLED[1] + 1)},
            "by_position": {p: ct.paired(f, pc, pb, sel & (pos == p))["diff"]
                            for p in ct.REPORT_POS if (sel & (pos == p)).sum() > 1},
            "top3": {"base": td.top_picks(rows, pb[sel], 3), "candidate": td.top_picks(rows, pc[sel], 3)},
        }
    result["results"] = results
    result["verdict"] = choose(results)
    result["seconds"] = round(time.time() - t0, 1)
    return result


def main(argv=None):
    if OUT.exists():
        print(f"{OUT.name} already holds the registered run's result; nothing run.")
        return 1
    registered = check_plan()
    print(f"plan sha256 {registered['sha256'][:12]} registered {registered['registered_at']}")
    result = run()
    result["plan_sha256"] = registered["sha256"]
    result["plan_registered_at"] = registered["registered_at"]
    result["inputs"] = registered["inputs"]
    result["plan"] = plan_text()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} appeared during the run; not overwritten")
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"  rows {result['rows']:,} in {result['games']:,} games; baseline {result['baseline_reproduced']}")
    for c, r in (result.get("results") or {}).items():
        p, s = r["pooled"], r["untouched_2026"]
        print(f"  {c:<10} pooled {p['diff']:+.5f} (SE {p['se_game']:.5f}, upper {r['rule']['pooled_upper']:+.5f})"
              f"  2026 {s['diff']:+.5f}  a={'pass' if r['rule']['a'] else 'fail'} "
              f"b={'pass' if r['rule']['b'] else 'fail'}")
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
