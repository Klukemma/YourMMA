"""The player's own injury tag and practice status, and Questionable
teammates (B1-08 with C1-08: one test, not two). Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
error or log loss of a model that reads these features.

  The question. nflverse's injury report carries each listed player's game
  status (Questionable, Doubtful, Out; Probable before 2016) and his final
  practice status of the week (did not practise, limited, full). No model
  reads the player's own line: the touchdown chance and the yards
  projections are "if he plays", and a player who plays through a
  Questionable tag after a missed practice is rated as if fully healthy.
  Teammates listed Questionable count for nothing in "who else is out"
  (nfl_vacated counts Out and Doubtful only). Does either help?

  What was seen before. Coverage only: the report has 24,672 Questionable,
  3,456 Doubtful and 17,094 Out rows in 2009-2026, Probable only before
  2016. The ticket replay's selected touchdown legs on Questionable players
  scored 35.3% where the model said 38.5% (n 719; r1_C approver) - the
  motivation, not a result of this test. Nothing below was tuned.

  The features, read before kickoff from the final injury report for the
  game's (season, week, team) - team codes OAK, SD, STL read as LV, LAC, LA;
  where a player has more than one line, the most severe status and the
  least practice count:
    OWN (the player himself, on his own row)
      inj_q     1 if his status is Questionable
      inj_d     1 if his status is Doubtful or Out (he was not expected to
                play, and took a snap)
      inj_dnp   1 if his final practice status is "Did Not Participate" or
                "Out (Definitely Will Not Play)"
      inj_lp    1 if it is "Limited Participation"
    QTEAM (teammates listed Questionable, touchdowns only)
      the Questionable list is built exactly as nfl_vacated's out list
      (nfl_td.build_base_with_state with these lists in place of Out and
      Doubtful: a listed player counts only if his last game was for this
      team, in season S or S - 1; his carry and target shares weighted by
      0.75^k), and each counted player's shares are multiplied by p_sit,
      his fitted chance of sitting:
        p_sit = (sat + 20 x prior) / (n + 20) over the counted Questionable
        listings of the SAME ERA (2009-2015, Probable still in use; 2016
        on) and the same final practice status (did not practise or out;
        limited; full or none), in games of 2013 on (snap counts start
        there) whose kickoff + 4 hours is at or before this game's kickoff;
        sat = he took no offensive snap in that game; prior = the same rate
        over every era (0.5 with none).
      For a player i, left out of his own sums when he is listed himself:
        qv_car, qv_tgt          the p_sit-weighted shares summed
        qv_car_pos, qv_tgt_pos  the same at i's position
        xtd_qv = implied / 7 x (0.34 adj_car + 0.66 adj_tgt), adj_car =
                 min(1, i's carry share / max(1 - vac_car - qv_car, 0.2)),
                 adj_tgt the same; log_xtd_qv = log(xtd_qv + 0.01)

  The candidates, a family of four (props_design.py, the vacated design):
    T_own  touchdowns  nfl_td.FEATURES + OWN
    R_own  rushing     nfl_props.ridge_columns("rush") + OWN
    C_own  receiving   nfl_props.ridge_columns("rec") + OWN
    T_q    touchdowns  nfl_td.FEATURES + QTEAM
  each against the shipped model refitted (it must equal nfl_td's or
  nfl_props' walk-forward on every row to 1e-6, or nothing is scored).

  The rows. Seasons 2014-2026, labelled, kickoff before 2026-12-23T00:00Z:
  every nfl_td row for T_own and T_q, the rows nfl_props measures rushing
  and receiving on for R_own and C_own. The input files and props_design.py
  are hashed into own_injury_test_plan.sha256 at registration and main()
  refuses to run if any has moved.

  The rule (B1-08's): a candidate passes only if BOTH
    (a) pooled 2014-2026: mean + z x SE(game) < 0, z = 2.4977, the
        two-sided 1 - 0.05/4 normal quantile (the family of four);
    (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and 2026 alone.
  T_own must also meet C1-08's rule, so it passes only if, beside (a) and
  (b):
    (c) 2020-2025: mean + 1.96 x SE(game) < 0;
    (d) 2020-2025, rows with inj_q = 1: the gap between the mean chance
        and the scoring rate is smaller for the candidate than for the
        baseline.
  Each candidate that passes ships into its own model in a separate change
  that reproduces these features on the same rows. This test changes
  nothing live.

  Secondary, reported and never a reason to ship: each season, by
  position; tagged rows by practice status (Questionable after no
  practice, limited, full or none; Doubtful or Out; untagged but limited
  or out of practice); for T_q the rows where p_sit-weighted shares at the
  position are 0.1 or more; each team-game's top three; coverage (share of
  rows with each tag, by season); the p_sit cells at the cut.

  Smallest detectable effect (G1-03: from --dry-run, props_design's
  predictors, which read no judged outcome; 80% power at z = 2.4977):
    T_own  0.00021 log loss (predicted SE 0.00006, 84728 rows in 3519
           games); the typical past effect of this kind is 0.00036: this test
           can see it.
    T_q    0.00010 log loss (predicted SE 0.00003, 84728 rows in 3519
           games); the typical past effect of this kind is 0.00036: this test
           can see it.
    R_own  0.0089 yards (predicted SE 0.0027, 25390 rows in 3519
           games); no yardstick for 'NFL rushing yards MAE' (fewer than 3
           past effects).
    C_own  0.0137 yards (predicted SE 0.0041, 53463 rows in 3519
           games); no yardstick for 'NFL receiving yards MAE' (fewer than 3
           past effects).
    The yards figures assume the null (outcomes centred on the baseline,
    2013's residuals); the vacated test's observed SEs (0.018 rushing,
    0.011 receiving) were larger, for features that moved more rows.
  A fail smaller than these is not evidence that the tag does nothing.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in own_injury_test_plan.sha256 and main() refuses
to run if it moves.

  * Registered 11c7c6b, 2026-12-23T01:42:07Z (sha256 c336afc963ac...),
    committed and pushed before the run.
  * The run, once, 2026-12-23 (own_injury_test.json, 32 s). The three
    baselines equalled the shipped models on every row (gap 0.0). 84,728
    touchdown rows, 25,390 rushing and 53,463 receiving rows in 3,519 games;
    4.0% of touchdown rows carry a Questionable tag; 7,357 Questionable
    teammates were counted.
  * ONE OF FOUR PASSES:
      R_own  rushing     MAE -0.009 yards (17.504 -> 17.495; SE 0.0027,
                         bound -0.0023); 2014-19 -0.007, 2020-25 -0.011,
                         2026 -0.002. PASS: ships into the rushing model.
      T_own  touchdowns  log loss -0.000034 (SE 0.000061, bound +0.000119);
                         2014-19 +0.000117, 2020-25 -0.000165, 2026
                         -0.000098. FAIL (a and b). C1-08's own parts held
                         (2020-25 bound -0.00004; the Questionable rows'
                         mean chance 21.4% -> 19.5% against 18.3% scored),
                         but the plan needs all four.
      C_own  receiving   MAE -0.010 yards (SE 0.0042, bound +0.0003);
                         2026 +0.0014. FAIL.
      T_q    touchdowns  log loss +0.000048 (SE 0.000033). FAIL: counting
                         Questionable teammates at their chance of sitting
                         made the touchdown chances slightly worse.
    VERDICT: R_own ships, in a separate change (nfl_props live). Nothing
    else changes.
  * Secondary: the gain sits where it should. Rushing after no practice
    -0.75 yards (94 rows), after limited -0.06 (656). Touchdowns after no
    practice -0.0058 log loss (349 rows), after limited -0.0018 (2,277).
    The top three per team-game scored 34.45% against 34.58% with T_own.
    The smallest detectable effects were 0.00021 (T_own) and 0.00010 (T_q)
    log loss: the touchdown fails are not proof the tag does nothing.

    python nfl/engine/experiments/own_injury_test.py [--dry-run | --register]
"""

import argparse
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
import nfl_vacated as nv   # noqa: E402
import props_design as pd_  # noqa: E402

PLAN_FILE = Path(__file__).with_name("own_injury_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
FAMILY = 4
Z = 2.4977
Z_C108 = 1.959964
CANDIDATES = ("T_own", "R_own", "C_own", "T_q")
OWN = ["inj_q", "inj_d", "inj_dnp", "inj_lp"]
QSUMS = ["qv_car", "qv_tgt", "qv_car_pos", "qv_tgt_pos"]
QTEAM = QSUMS + ["xtd_qv", "log_xtd_qv"]
SEVERITY = {"Out": 4, "Doubtful": 3, "Questionable": 2, "Probable": 1}
DNP = ("Did Not Participate In Practice", "Out (Definitely Will Not Play)")
LP = ("Limited Participation in Practice",)
PRIOR_N = 20.0
FINAL_AFTER = pd.Timedelta(hours=4)
ERA_FROM = 2016
HEAVY_Q = 0.1
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES,
          "approach": nd.DATA / "approach.csv.gz", "approach_players": nd.DATA / "approach_players.csv.gz",
          "props_design": pd_.HERE}


# ---------------------------------------------------------------- the features

def report_lines(injuries):
    """One line per (season, week, team, gsis_id): the most severe status and
    the least practice, as the plan's columns plus `status` and `practice`
    (0 full or none, 1 limited, 2 did not practise or out)."""
    i = injuries.dropna(subset=["gsis_id"]).copy()
    i["team"] = i["team"].replace(nv.TEAM_CODES)
    i["sev"] = i["report_status"].map(SEVERITY).fillna(0)
    i["practice"] = np.select([i["practice_status"].isin(DNP), i["practice_status"].isin(LP)], [2, 1], 0)
    g = i.groupby(["season", "week", "team", "gsis_id"], as_index=False).agg(sev=("sev", "max"),
                                                                              practice=("practice", "max"))
    g["inj_q"] = (g["sev"] == 2).astype(float)
    g["inj_d"] = (g["sev"] >= 3).astype(float)
    g["inj_dnp"] = (g["practice"] == 2).astype(float)
    g["inj_lp"] = (g["practice"] == 1).astype(float)
    g["season"] = g["season"].astype(int)
    g["week"] = g["week"].astype(int)
    return g


def add_own(frame, lines):
    """`frame` (season, week, team, gsis_id) with OWN (0 where unlisted)."""
    f = frame.merge(lines[["season", "week", "team", "gsis_id"] + OWN],
                    on=["season", "week", "team", "gsis_id"], how="left", validate="many_to_one")
    for c in OWN:
        f[c] = f[c].fillna(0.0)
    return f


def q_lists(lines):
    """{(season, week, team): [gsis ids listed Questionable]}."""
    q = lines[lines["inj_q"] == 1]
    out = {}
    for key, g in zip(zip(q["season"], q["week"], q["team"]), q["gsis_id"]):
        out.setdefault(key, []).append(g)
    return out


def q_listed(games, lines_td, rep):
    """nfl_vacated's listed rows for the Questionable lists, with each
    entry's practice cell, era, kickoff and sat (no offensive snap)."""
    listed = nt.build_base_with_state(games, lines_td, outs=q_lists(rep))[1]["listed"]
    g = games.set_index("game_id")
    listed["kickoff"] = pd.to_datetime(listed["game_id"].map(g["kickoff"]), utc=True)
    listed["season"] = listed["game_id"].map(g["season"]).astype(int)
    listed["week"] = listed["game_id"].map(g["week"]).astype(int)
    listed["played"] = listed["game_id"].map(g["played"]).astype(bool)
    listed = listed.merge(rep[["season", "week", "team", "gsis_id", "practice"]],
                          on=["season", "week", "team", "gsis_id"], how="left", validate="many_to_one")
    listed["practice"] = listed["practice"].fillna(0).astype(int)
    listed["era"] = (listed["season"] >= ERA_FROM).astype(int)
    snapped = set(zip(lines_td.loc[lines_td["in_snaps"], "game_id"], lines_td.loc[lines_td["in_snaps"], "gsis_id"]))
    with_stats = set(lines_td.loc[lines_td["has_stats"], "game_id"]) | set(lines_td.loc[lines_td["in_snaps"], "game_id"])
    listed["known"] = (listed["played"] & listed["game_id"].isin(with_stats)
                       & (listed["season"] >= nd.FIRST_SNAP_SEASON))
    listed["sat"] = [float((gid, j) not in snapped) for gid, j in zip(listed["game_id"], listed["gsis_id"])]
    return listed


def p_sit(listed):
    """Each listed row's p_sit, from earlier known listings only (the
    plan's rule)."""
    known = listed[listed["known"]].sort_values("kickoff", kind="mergesort")
    out = np.full(len(listed), np.nan)
    kick = listed["kickoff"].to_numpy()
    for cell in range(3):
        k_all = known[known["practice"] == cell]
        r_all = (k_all["kickoff"] + FINAL_AFTER).to_numpy()
        cs_all = np.r_[0.0, np.cumsum(k_all["sat"].to_numpy())]
        for era in (0, 1):
            k_era = k_all[k_all["era"] == era]
            r_era = (k_era["kickoff"] + FINAL_AFTER).to_numpy()
            cs_era = np.r_[0.0, np.cumsum(k_era["sat"].to_numpy())]
            m = ((listed["practice"] == cell) & (listed["era"] == era)).to_numpy()
            if not m.any():
                continue
            n_all = np.searchsorted(r_all, kick[m], side="right")
            prior = np.where(n_all > 0, cs_all[n_all] / np.maximum(n_all, 1), 0.5)
            n = np.searchsorted(r_era, kick[m], side="right")
            out[m] = (cs_era[n] + PRIOR_N * prior) / (n + PRIOR_N)
    return out


def add_q(frame, qlisted):
    """`frame` (nfl_td's, with VAC_TD) with QTEAM."""
    q = qlisted.assign(car=qlisted["car"] * qlisted["p_sit"], tgt=qlisted["tgt"] * qlisted["p_sit"])
    f = frame.copy()
    team = q.groupby(["game_id", "team"])[["car", "tgt"]].sum().rename(
        columns={"car": "qv_car", "tgt": "qv_tgt"}).reset_index()
    pos = q.groupby(["game_id", "team", "position"])[["car", "tgt"]].sum().rename(
        columns={"car": "qv_car_pos", "tgt": "qv_tgt_pos"}).reset_index()
    own = q[["game_id", "gsis_id", "car", "tgt"]].rename(columns={"car": "own_car", "tgt": "own_tgt"})
    f = f.merge(team, on=["game_id", "team"], how="left", validate="many_to_one")
    f = f.merge(pos, on=["game_id", "team", "position"], how="left", validate="many_to_one")
    f = f.merge(own, on=["game_id", "gsis_id"], how="left", validate="many_to_one")
    for c in QSUMS + ["own_car", "own_tgt"]:
        f[c] = f[c].astype(float).fillna(0.0)
    f["qv_car"] -= f["own_car"]
    f["qv_tgt"] -= f["own_tgt"]
    f["qv_car_pos"] -= f["own_car"]
    f["qv_tgt_pos"] -= f["own_tgt"]
    for c in QSUMS:
        f[c] = f[c].clip(lower=0.0)
    adj_car = (f["ew_carry_share"] / np.maximum(1 - f["vac_car"] - f["qv_car"], nv.MIN_DENOM)).clip(upper=1.0)
    adj_tgt = (f["ew_target_share"] / np.maximum(1 - f["vac_tgt"] - f["qv_tgt"], nv.MIN_DENOM)).clip(upper=1.0)
    f["xtd_qv"] = f["implied"] / nv.POINTS_PER_TD * (nv.RUSH_TD_SHARE * adj_car + (1 - nv.RUSH_TD_SHARE) * adj_tgt)
    f["log_xtd_qv"] = np.log(f["xtd_qv"] + 0.01)
    return f.drop(columns=["own_car", "own_tgt"])


def build():
    """(touchdown frame with OWN and QTEAM, yards frame with OWN, the
    Questionable listed rows with p_sit)."""
    games, lines, frame, state = pd_.load_core()
    rep = report_lines(nd.load_injuries())
    ql = q_listed(games, lines, rep)
    ql["p_sit"] = p_sit(ql)
    f = add_q(add_own(frame, rep), ql)
    pf = add_own(pd_.yards_frame(games, state), rep)
    return games, f, pf, ql


# ---------------------------------------------------------------- the run

def masks_own(frame):
    q, d = frame["inj_q"] == 1, frame["inj_d"] == 1
    dnp, lp = frame["inj_dnp"] == 1, frame["inj_lp"] == 1
    return {"q_after_no_practice": (q & dnp).to_numpy(), "q_after_limited": (q & lp).to_numpy(),
            "q_after_full_or_none": (q & ~dnp & ~lp).to_numpy(), "doubtful_or_out": d.to_numpy(),
            "untagged_limited_or_out_of_practice": (~q & ~d & (dnp | lp)).to_numpy()}


def calib_q(frame, pb, pc, sel):
    """C1-08 (d): 2020-2025, inj_q = 1 rows: mean chance against scoring
    rate, baseline and candidate."""
    m = sel & frame["season"].between(2020, 2025).to_numpy() & (frame["inj_q"] == 1).to_numpy()
    y = frame["scored"].to_numpy(float)[m]
    b, c = pb.to_numpy(float)[m], pc.to_numpy(float)[m]
    if not m.any():
        return {"rows": 0, "pass": False}
    rate = float(y.mean())
    return {"rows": int(m.sum()), "scored": rate, "base_mean": float(b.mean()), "cand_mean": float(c.mean()),
            "base_gap": abs(float(b.mean()) - rate), "cand_gap": abs(float(c.mean()) - rate),
            "pass": abs(float(c.mean()) - rate) < abs(float(b.mean()) - rate)}


def coverage(frame, sel):
    f = frame[sel]
    return {int(s): {c: float(g[c].mean()) for c in OWN} for s, g in f.groupby("season")}


def run(dry=False):
    t0 = time.time()
    games, f, pf, ql = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
           "features": {"OWN": OWN, "QTEAM": QTEAM}, "checks": {}}
    pb_td, chk = pd_.td_baseline(f)
    out["checks"]["td_baseline"] = chk
    cand_td = {"T_own": pd_.td_walk(f, list(nt.FEATURES) + OWN), "T_q": pd_.td_walk(f, list(nt.FEATURES) + QTEAM)}
    yards = {}
    for name, stat in (("R_own", "rush"), ("C_own", "rec")):
        pb, chk = pd_.yards_baseline(pf, stat)
        out["checks"][f"{stat}_baseline"] = chk
        yards[name] = (stat, pb, pd_.yards_walk(pf, stat, npr.ridge_columns(stat) + OWN))
    if dry:
        kinds = {"rush": "NFL rushing yards MAE", "rec": "NFL receiving yards MAE"}
        dr = {k: pd_.td_dry_run(f, pb_td, v, CUT, Z) for k, v in cand_td.items()}
        dr.update({k: pd_.yards_dry_run(pf, s, b, c, CUT, Z, kinds[s]) for k, (s, b, c) in yards.items()})
        dr["checks"] = out["checks"]
        dr["seconds"] = round(time.time() - t0, 1)
        return dr
    for name, pc in cand_td.items():
        if not out["checks"]["td_baseline"]["ok"]:
            out[name] = {"scored": False, "checks": out["checks"]["td_baseline"]}
            continue
        masks = masks_own(f) if name == "T_own" else {
            "heavy_q_at_position": ((f["qv_car_pos"] + f["qv_tgt_pos"]) >= HEAVY_Q).to_numpy(),
            "any_q_teammate": ((f["qv_car"] + f["qv_tgt"]) > 0).to_numpy()}
        r, sel = pd_.score_td(f, pb_td, pc, CUT, Z, masks)
        if name == "T_own":
            p2025 = r["parts"]["2020-2025"]
            c = {"upper_95": p2025["diff"] + Z_C108 * p2025["se_game"], "calibration_q": calib_q(f, pb_td, pc, sel)}
            c["c"] = bool(c["upper_95"] < 0)
            c["d"] = bool(c["calibration_q"]["pass"])
            r["c108"] = c
            r["rule"]["pass"] = bool(r["rule"]["pass"] and c["c"] and c["d"])
            out["coverage"] = coverage(f, sel)
        r["scored"] = True
        out[name] = r
    for name, (stat, pb, pc) in yards.items():
        if not out["checks"][f"{stat}_baseline"]["ok"]:
            out[name] = {"scored": False, "checks": out["checks"][f"{stat}_baseline"]}
            continue
        r, _ = pd_.score_yards(pf, stat, pb, pc, CUT, Z, masks_own(pf))
        r["scored"] = True
        out[name] = r
    cells = ql[ql["kickoff"] < CUT]
    last = cells.sort_values("kickoff").groupby(["era", "practice"]).tail(1)
    out["p_sit_at_cut"] = {f"era{int(e)}_practice{int(p)}": float(v)
                           for e, p, v in zip(last["era"], last["practice"], last["p_sit"])}
    out["q_listed_rows"] = int((ql["kickoff"] < CUT).sum())
    out["verdict"] = {"ship": [c for c in CANDIDATES if out[c].get("scored") and out[c]["rule"]["pass"]],
                      "not_scored": [c for c in CANDIDATES if not out[c].get("scored")]}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power estimate only; reads no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    import json
    if a.register:
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "own_injury_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "own_injury_test")
    result = run()
    result.update(plan_sha256=stored["sha256"], plan_registered_at=stored["registered_at"],
                  inputs=stored["inputs"], plan=pd_.plan_text(__doc__))
    pd_.write_once(OUT, result)
    for c in CANDIDATES:
        print(pd_.summary_line(c, result[c]))
    if result["T_own"].get("c108"):
        print("  T_own C1-08:", json.dumps({k: v for k, v in result["T_own"]["c108"].items()}, default=float))
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
