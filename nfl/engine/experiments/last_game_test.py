"""Last-game snap signals: injury exits and role changes (B1-09), in the
touchdown and yards models. Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
error or log loss of a model that reads these features.

  The question. A game a player left hurt in the first quarter, or was
  benched in, counts in his weighted averages like any other: a low number
  at weight 0.25. Is the last game, read on its own, news about the next
  one (a lingering injury, a lost role, a promotion starting)?

  What was seen before. Nothing measured here. The approver's estimate:
  it touches about 5% of rows; the ideator's size had no control group,
  so the size is unknown and this test decides it. Nothing below was tuned.

  The features, for a player's row in a game, read from his last game
  before it (the last game in which he has a line - a snap or a box-score
  stat - for any team, folded in by nfl_td's pass over the lines):
    l1_snap      his offence snap share in that game; where that line has
                 no snap count, or there is no earlier game, his weighted
                 snap share as this row carries it (ew_snap_pct)
    partial_last 1 if that line has a snap count and l1_snap is under half
                 his weighted snap share as nfl_td carried it INTO that
                 game (ew_snap_pct on nfl_td's row of that game, which must
                 exist and be above 0); else 0
    l1_d_car     his carries / his team's carries in that game (0 when the
                 team had none), less his weighted carry share as this
                 row's model carries it (ew_carry_share); 0 with no earlier
                 game
    l1_d_tgt     the same for targets (ew_target_share)
  Version 1, as the improved idea says: no interaction with the injury
  report, no first-game-back flag.

  The candidates, a family of three (props_design.py, the vacated design),
  each against the shipped model refitted (it must equal nfl_td's or
  nfl_props' walk-forward on every row to 1e-6, or nothing is scored):
    T  touchdowns  nfl_td.FEATURES + the four
    R  rushing     nfl_props.ridge_columns("rush") + the four
    C  receiving   nfl_props.ridge_columns("rec") + the four
  ("on top of whatever is shipped then": the rushing baseline reads the
  player's own injury tag (own_injury_test.py) and returning teammates
  (returning_test.py); the touchdown and receiving baselines are as they
  were.)

  The rows. Seasons 2014-2026, labelled, kickoff before 2026-12-23T00:00Z:
  every nfl_td row for T, the rows nfl_props measures rushing and receiving
  on for R and C. The input files and props_design.py are hashed into
  last_game_test_plan.sha256 at registration and main() refuses to run if
  any has moved.

  The rule: a candidate passes only if BOTH
    (a) pooled 2014-2026: mean + z x SE(game) < 0, z = 2.3940, the
        two-sided 1 - 0.05/3 normal quantile (the family of three);
    (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and 2026 alone.
  Each candidate that passes ships into its own model in a separate change
  that reproduces these features on the same rows. This test changes
  nothing live.

  Secondary, reported and never a reason to ship: each season, by
  position; the rows with partial_last = 1; the rows with a share change
  above 0.2 (|l1_d_car| > 0.2 or |l1_d_tgt| > 0.2); each team-game's top
  three (T); the share of games over the projection (R, C).

  Smallest detectable effect (G1-03: from --dry-run, props_design's
  predictors, which read no judged outcome; 80% power at z = 2.3940):
    T  0.00030 log loss (predicted SE 0.00009, 84728 rows in 3519
       games); the typical past effect of this kind is 0.00030:
       underpowered, a fail is not evidence of no effect.
    R  0.0388 yards (predicted SE 0.0120, 25390 rows in 3519 games); no
       yardstick for 'NFL rushing yards MAE' (fewer than 3 past effects).
    C  0.0189 yards (predicted SE 0.0058, 53463 rows in 3519 games); no
       yardstick for 'NFL receiving yards MAE' (fewer than 3 past effects).
    The yards figures assume the null (outcomes centred on the baseline,
    2013's residuals drawn by fifth of the projection). The dry run
    counted 10,033 partial_last rows and 1,561 with a share change above
    0.2 among the 84,728 touchdown rows of 2014-2026: more than the
    approver's 5%. A fail smaller than these is not evidence that the
    last game says nothing.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in last_game_test_plan.sha256 and main() refuses to
run if it moves.

  * Registered cd5d876, 2026-12-23 (sha256 2eb6b9bc1795...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (last_game_test.json, 69 s). The three
    baselines equalled the shipped models on every row (gap 0.0).
  * ALL THREE PASS:
      T  touchdowns  log loss -0.000266 (0.39769 -> 0.39742; SE 0.000090,
                     bound -0.000050); 2014-19 -0.00037, 2020-25 -0.00017,
                     2026 -0.00023.
      R  rushing     MAE -0.071 yards (17.470 -> 17.399; SE 0.0118, bound
                     -0.043); 2014-19 -0.080, 2020-25 -0.068, 2026 -0.031.
      C  receiving   MAE -0.045 yards (18.872 -> 18.827; SE 0.0060, bound
                     -0.030); 2014-19 -0.050, 2020-25 -0.044, 2026 -0.016.
    VERDICT: all three ship, each into its own model, in a separate change.
  * Secondary: after a partial game, touchdowns -0.0011 log loss (10,033
    rows), rushing -0.24 yards (2,834), receiving -0.22 (4,552); after a
    share change above 0.2, -0.0014, -0.43 and -0.08. The touchdown top
    three per team-game scored 34.55% against 34.58%; the share over the
    projection stayed at 50.4% (rushing) and 49.7% (receiving). Every
    season but three (touchdowns 2020, 2022, 2024, each under +0.00007)
    was better.

    python nfl/engine/experiments/last_game_test.py [--dry-run | --register]
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nfl_data as nd      # noqa: E402
import nfl_props as npr    # noqa: E402
import nfl_td as nt        # noqa: E402
import props_design as pd_  # noqa: E402

PLAN_FILE = Path(__file__).with_name("last_game_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
Z = 2.3940
CANDIDATES = ("T", "R", "C")
LAST = ["l1_snap", "partial_last", "l1_d_car", "l1_d_tgt"]
PARTIAL = 0.5
BIG_CHANGE = 0.2
YARD = {"R": "rush", "C": "rec"}
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES,
          "approach": nd.DATA / "approach.csv.gz", "approach_players": nd.DATA / "approach_players.csv.gz",
          "props_design": pd_.HERE}


# ---------------------------------------------------------------- the features

def last_games(games, lines, td_frame):
    """{(game_id, gsis_id): (l1 pct or NaN, l1 carry share, l1 target share,
    ew snap carried into that last game or NaN)} for every line a player
    has, read from his previous line in a played game (nfl_td's order)."""
    played = games[games["played"].astype(bool)]
    order = {g: i for i, g in enumerate(games["game_id"])}
    ln = lines[lines["game_id"].isin(set(games["game_id"]))].copy()
    ln["order"] = ln["game_id"].map(order)
    tot = ln[ln["game_id"].isin(set(played["game_id"]))].groupby(["game_id", "team"])[["carries", "targets"]].sum()
    ln = ln.join(tot.rename(columns={"carries": "tc", "targets": "tt"}), on=["game_id", "team"])
    ln["car_sh"] = np.where(ln["tc"] > 0, ln["carries"] / ln["tc"].where(ln["tc"] > 0, 1), 0.0)
    ln["tgt_sh"] = np.where(ln["tt"] > 0, ln["targets"] / ln["tt"].where(ln["tt"] > 0, 1), 0.0)
    ln["pct"] = np.where(ln["in_snaps"].astype(bool), ln["offense_pct"].astype(float), np.nan)
    ew_in = td_frame.set_index(["game_id", "gsis_id"])["ew_snap_pct"]
    ew_in = ew_in[~ew_in.index.duplicated()]
    ln["ew_in"] = pd.MultiIndex.from_frame(ln[["game_id", "gsis_id"]]).map(ew_in.to_dict().get)
    ln = ln.sort_values(["order"], kind="mergesort")
    out, last = {}, {}
    folded = set(played["game_id"])
    for gid, j, pct, cs, ts, ew in zip(ln["game_id"], ln["gsis_id"], ln["pct"], ln["car_sh"], ln["tgt_sh"],
                                        ln["ew_in"]):
        if j in last:
            out[(gid, j)] = last[j]
        if gid in folded:
            last[j] = (pct, cs if cs == cs else 0.0, ts if ts == ts else 0.0,
                       float(ew) if ew is not None and ew == ew else np.nan)
    return out


def add_last(frame, table):
    """`frame` (nfl_td's or nfl_props', with ew_snap_pct, ew_carry_share,
    ew_target_share) with LAST."""
    f = frame.copy()
    rows = [table.get(k) for k in zip(f["game_id"], f["gsis_id"])]
    has = np.array([r is not None for r in rows])
    pct = np.array([r[0] if r is not None else np.nan for r in rows], dtype=float)
    car = np.array([r[1] if r is not None else np.nan for r in rows], dtype=float)
    tgt = np.array([r[2] if r is not None else np.nan for r in rows], dtype=float)
    ew_in = np.array([r[3] if r is not None else np.nan for r in rows], dtype=float)
    snapped = has & np.isfinite(pct)
    f["l1_snap"] = np.where(snapped, pct, f["ew_snap_pct"].astype(float))
    f["partial_last"] = (snapped & np.isfinite(ew_in) & (np.nan_to_num(ew_in) > 0)
                         & (np.nan_to_num(pct) < PARTIAL * np.nan_to_num(ew_in))).astype(float)
    f["l1_d_car"] = np.where(has, car - f["ew_carry_share"].astype(float), 0.0)
    f["l1_d_tgt"] = np.where(has, tgt - f["ew_target_share"].astype(float), 0.0)
    return f


def build():
    games, lines, frame, state = pd_.load_core()
    table = last_games(games, lines, frame)
    f = add_last(frame, table)
    pf = add_last(pd_.yards_frame(games, state), table)
    return games, f, pf


# ---------------------------------------------------------------- the run

def masks(frame):
    return {"partial_last": (frame["partial_last"] == 1).to_numpy(),
            "share_change_above_0.2": ((frame["l1_d_car"].abs() > BIG_CHANGE)
                                       | (frame["l1_d_tgt"].abs() > BIG_CHANGE)).to_numpy()}


def _counts(f):
    m = pd.to_datetime(f["kickoff"], utc=True) < CUT
    f = f[m & (f["season"] >= 2014)]
    return {"rows": int(len(f)), "partial_last": int((f["partial_last"] == 1).sum()),
            "share_change_above_0.2": int(masks(f)["share_change_above_0.2"].sum())}


def run(dry=False):
    t0 = time.time()
    games, f, pf = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
           "features": LAST, "checks": {}, "counts": {"td": _counts(f), "yards": _counts(pf)}}
    pb_td, chk = pd_.td_baseline(f)
    out["checks"]["td_baseline"] = chk
    pc_td = pd_.td_walk(f, list(nt.FEATURES) + LAST)
    yards = {}
    for name, stat in YARD.items():
        pb, chk = pd_.yards_baseline(pf, stat)
        out["checks"][f"{stat}_baseline"] = chk
        yards[name] = (stat, pb, pd_.yards_walk(pf, stat, npr.ridge_columns(stat) + LAST))
    if dry:
        kinds = {"rush": "NFL rushing yards MAE", "rec": "NFL receiving yards MAE"}
        dr = {"T": pd_.td_dry_run(f, pb_td, pc_td, CUT, Z)}
        dr.update({k: pd_.yards_dry_run(pf, s, b, c, CUT, Z, kinds[s]) for k, (s, b, c) in yards.items()})
        dr["checks"], dr["counts"] = out["checks"], out["counts"]
        dr["seconds"] = round(time.time() - t0, 1)
        return dr
    if out["checks"]["td_baseline"]["ok"]:
        r, _ = pd_.score_td(f, pb_td, pc_td, CUT, Z, masks(f))
        r["scored"] = True
        out["T"] = r
    else:
        out["T"] = {"scored": False, "checks": out["checks"]["td_baseline"]}
    for name, (stat, pb, pc) in yards.items():
        if not out["checks"][f"{stat}_baseline"]["ok"]:
            out[name] = {"scored": False, "checks": out["checks"][f"{stat}_baseline"]}
            continue
        r, _ = pd_.score_yards(pf, stat, pb, pc, CUT, Z, masks(pf))
        r["scored"] = True
        out[name] = r
    out["verdict"] = {"ship": [c for c in CANDIDATES if out[c].get("scored") and out[c]["rule"]["pass"]],
                      "not_scored": [c for c in CANDIDATES if not out[c].get("scored")]}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power estimate only; reads no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "last_game_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "last_game_test")
    result = run()
    result.update(plan_sha256=stored["sha256"], plan_registered_at=stored["registered_at"],
                  inputs=stored["inputs"], plan=pd_.plan_text(__doc__))
    pd_.write_once(OUT, result)
    for c in CANDIDATES:
        print(pd_.summary_line(c, result[c]))
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
