"""Returning teammates: the reverse of "who else is out" (B1-06), in the
touchdown and yards models. Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
error or log loss of a model that reads these features.

  The question. When a starter misses games, his teammates' weighted
  shares of carries and targets climb, and they stay high after he comes
  back: nfl_vacated's "who else is out" drops to 0 the week he is off the
  report, while the backup's inflated average is still in the model. Does
  handing the starter's absorbed share back, the week he returns, help?

  What was seen before. Coverage only, reading who took a snap and no
  touchdown or yard (2014-2026): of the players with a share of 0.1 or more
  who came back after missing k >= 1 of the team's games, 54% were on that
  game's injury report with a status other than Out or Doubtful; of all
  players so listed, 63% took a snap; of players listed Out or Doubtful
  for the team's previous game and not this one, 54% did (61% at a share
  of 0.1 or more). Nothing else, and nothing below was tuned.

  Who counts as returning. The approved idea is "a teammate who missed the
  team's last k games and is not listed Out or Doubtful now". Read
  literally, that includes every player cut or on injured reserve (neither
  is on the report), every week, for the rest of the season. So a teammate
  j counts only with a sign before kickoff that he is back, either
    (A) he is on this game's final injury report with a status other than
        Out or Doubtful (Questionable, Probable, or none: practising), or
    (B) he was listed Out or Doubtful for the team's previous game and is
        not listed Out or Doubtful for this one,
  and his last game was for this team, in season S or S - 1, and he missed
  the team's last k >= 1 games (k = the team's games since his last game
  for it: nfl_vacated's k; nfl_td.build_base_with_state makes the list with
  these lists in place of the out lists). Team codes OAK, SD and STL read as
  LV, LAC and LA. Questionable counts as playing, as in the shipped
  features; there is no chance-he-sits and no first-game-back flag
  (version 1).

  The features, for a player i of that team-game, left out of his own sums
  when he is the one returning. j's returned share is his carry (target)
  share as nfl_td carries it into the game times (1 - 0.75^k): the part of
  his absence his teammates' weighted shares took in.
    ret_car, ret_tgt          the returned shares summed
    ret_car_pos, ret_tgt_pos  the same over returning players at i's position
    adj_car = min(1, i's carry share x max(1 - ret_car, 0.2) /
                     max(1 - vac_car, 0.2)); adj_tgt the same
  with i's shares as his own model carries them (nfl_td's for touchdowns,
  nfl_props' for yards) and vac_* the shipped who-else-is-out sums.
    touchdowns  xtd_ret = implied / 7 x (0.34 adj_car + 0.66 adj_tgt),
                log_xtd_ret = log(xtd_ret + 0.01)
    yards       x_rush_ret = implied x adj_car, x_rec_ret = implied x adj_tgt

  The candidates, a family of three (props_design.py, the vacated design),
  each against the shipped model refitted (it must equal nfl_td's or
  nfl_props' walk-forward on every row to 1e-6, or nothing is scored):
    T  touchdowns  nfl_td.FEATURES + the four sums + xtd_ret, log_xtd_ret
    R  rushing     nfl_props.ridge_columns("rush") + the four sums +
                   x_rush_ret, x_rec_ret
    C  receiving   nfl_props.ridge_columns("rec") + the same six
  ("on top of whatever is shipped then": the rushing baseline already reads
  the player's own injury tag, shipped by own_injury_test.py.)

  The rows. Seasons 2014-2026, labelled, kickoff before 2026-12-23T00:00Z:
  every nfl_td row for T, the rows nfl_props measures rushing and receiving
  on for R and C. The input files and props_design.py are hashed into
  returning_test_plan.sha256 at registration and main() refuses to run if
  any has moved.

  The rule: a candidate passes only if BOTH
    (a) pooled 2014-2026: mean + z x SE(game) < 0, z = 2.3940, the
        two-sided 1 - 0.05/3 normal quantile (the family of three);
    (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and 2026 alone.
  Each candidate that passes ships into its own model in a separate change
  that reproduces these features on the same rows. This test changes
  nothing live.

  Secondary, reported and never a reason to ship: each season, by
  position; the rows where the returned shares at the player's position
  are 0.2 or more (ret_car_pos + ret_tgt_pos >= 0.2); (A) and (B) rows
  apart; each team-game's top three (T); the share of games over the
  projection (R, C).

  Smallest detectable effect (G1-03: from --dry-run, props_design's
  predictors, which read no judged outcome; 80% power at z = 2.3940):
    T  0.00020 log loss (predicted SE 0.00006, 84728 rows in 3519
       games); the typical past effect of this kind is 0.00035: this test
       can see it.
    R  0.0268 yards (predicted SE 0.0083, 25390 rows in 3519 games); no
       yardstick for 'NFL rushing yards MAE' (fewer than 3 past effects).
    C  0.0083 yards (predicted SE 0.0026, 53463 rows in 3519 games); no
       yardstick for 'NFL receiving yards MAE' (fewer than 3 past effects).
    The yards figures assume the null (outcomes centred on the baseline,
    2013's residuals drawn by fifth of the projection). A fail smaller
    than these is not evidence that returns do nothing.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in returning_test_plan.sha256 and main() refuses to
run if it moves.

  * Registered 2b9eaca, 2026-12-23 (sha256 e59c980745f6...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (returning_test.json, 30 s). The three
    baselines equalled the shipped models on every row (gap 0.0). 6,505
    returning players were counted (5,496 on the report, 1,009 off it after
    an Out week); 38,833 touchdown rows had one or more.
  * ONE OF THREE PASSES:
      R  rushing     MAE -0.025 yards (17.495 -> 17.470; SE 0.0083, bound
                     -0.0048); 2014-19 -0.015, 2020-25 -0.031, 2026 -0.048.
                     PASS: ships into the rushing model.
      T  touchdowns  log loss -0.000041 (SE 0.000053, bound +0.000085);
                     2014-19 +0.000054. FAIL.
      C  receiving   MAE -0.004 yards (SE 0.0026, bound +0.0025), every part
                     below 0 but the pooled bound is not. FAIL.
    VERDICT: R ships, in a separate change (nfl_props live).
  * Secondary: where the returned share at the player's position was 0.2
    or more, rushing -1.17 yards (564 rows), receiving -0.21 (570),
    touchdowns -0.0095 log loss (771). Returns read off the report after an
    Out week (B) did slightly worse than those on it (A) in all three. The
    top three per team-game scored 34.62% against 34.58%.

    python nfl/engine/experiments/returning_test.py [--dry-run | --register]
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
import nfl_vacated as nv   # noqa: E402
import props_design as pd_  # noqa: E402

PLAN_FILE = Path(__file__).with_name("returning_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
Z = 2.3940
CANDIDATES = ("T", "R", "C")
OUT_STATUSES = ("Out", "Doubtful")
KEEP = 0.75
HEAVY = 0.2
RET_SUMS = ["ret_car", "ret_tgt", "ret_car_pos", "ret_tgt_pos"]
RET_TD = RET_SUMS + ["xtd_ret", "log_xtd_ret"]
RET_YARDS = RET_SUMS + ["x_rush_ret", "x_rec_ret"]
YARD = {"R": "rush", "C": "rec"}
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES,
          "approach": nd.DATA / "approach.csv.gz", "approach_players": nd.DATA / "approach_players.csv.gz",
          "props_design": pd_.HERE}


# ---------------------------------------------------------------- the features

def return_lists(injuries, games):
    """{(season, week, team): [gsis ids]} who may be returning (the plan's
    A or B), and {(season, week, team, gsis): "A" or "B"}."""
    i = injuries.dropna(subset=["gsis_id"]).copy()
    i["team"] = i["team"].replace(nv.TEAM_CODES)
    i["season"] = i["season"].astype(int)
    i["week"] = i["week"].astype(int)
    out_now = i[i["report_status"].isin(OUT_STATUSES)]
    od = set(zip(out_now["season"], out_now["week"], out_now["team"], out_now["gsis_id"]))
    od_by = {}
    for s, w, t, j in od:
        od_by.setdefault((s, w, t), set()).add(j)
    lists, why = {}, {}
    on = i[~i["report_status"].isin(OUT_STATUSES)]
    for s, w, t, j in zip(on["season"], on["week"], on["team"], on["gsis_id"]):
        if (s, w, t, j) not in why and (s, w, t, j) not in od:
            lists.setdefault((s, w, t), []).append(j)
            why[(s, w, t, j)] = "A"
    tg = pd.concat([games[["season", "week", "kickoff", "home"]].rename(columns={"home": "team"}),
                    games[["season", "week", "kickoff", "away"]].rename(columns={"away": "team"})])
    tg = tg.sort_values(["kickoff", "team"], kind="mergesort")
    prev = tg.groupby("team")[["season", "week"]].shift()
    for s, w, t, ps, pw in zip(tg["season"], tg["week"], tg["team"], prev["season"], prev["week"]):
        if ps != ps:
            continue
        for j in sorted(od_by.get((int(ps), int(pw), t), ())):
            key = (int(s), int(w), t, j)
            if key in od or key in why:
                continue
            lists.setdefault((int(s), int(w), t), []).append(j)
            why[key] = "B"
    return lists, why


def returning(games, lines, injuries):
    """The counted returning players: game_id, team, gsis_id, position,
    car and tgt (each the share times (1 - 0.75^k)), k, why."""
    lists, why = return_lists(injuries, games)
    listed = nt.build_base_with_state(games, lines, outs=lists)[1]["listed"]
    listed = listed[listed["k"] >= 1].copy()
    w = KEEP ** listed["k"].astype(float)
    listed["car"] = listed["car"] / w * (1 - w)
    listed["tgt"] = listed["tgt"] / w * (1 - w)
    g = games.set_index("game_id")
    key = zip(listed["game_id"].map(g["season"]).astype(int), listed["game_id"].map(g["week"]).astype(int),
              listed["team"], listed["gsis_id"])
    listed["why"] = [why.get(k) for k in key]
    return listed.reset_index(drop=True)


def add_returning(frame, ret, kind):
    """`frame` (nfl_td's or nfl_props', with the shipped vac_* columns)
    with RET_TD (kind 'td') or RET_YARDS (kind 'yards')."""
    f = frame.copy()
    team = ret.groupby(["game_id", "team"])[["car", "tgt"]].sum().rename(
        columns={"car": "ret_car", "tgt": "ret_tgt"}).reset_index()
    pos = ret.groupby(["game_id", "team", "position"])[["car", "tgt"]].sum().rename(
        columns={"car": "ret_car_pos", "tgt": "ret_tgt_pos"}).reset_index()
    own = ret[["game_id", "gsis_id", "car", "tgt"]].rename(columns={"car": "own_car", "tgt": "own_tgt"})
    f = f.merge(team, on=["game_id", "team"], how="left", validate="many_to_one")
    f = f.merge(pos, on=["game_id", "team", "position"], how="left", validate="many_to_one")
    f = f.merge(own, on=["game_id", "gsis_id"], how="left", validate="many_to_one")
    for c in RET_SUMS + ["own_car", "own_tgt"]:
        f[c] = f[c].astype(float).fillna(0.0)
    f["ret_car"] -= f["own_car"]
    f["ret_tgt"] -= f["own_tgt"]
    f["ret_car_pos"] -= f["own_car"]
    f["ret_tgt_pos"] -= f["own_tgt"]
    for c in RET_SUMS:
        f[c] = f[c].clip(lower=0.0)
    m = nv.MIN_DENOM
    adj_car = (f["ew_carry_share"] * np.maximum(1 - f["ret_car"], m) / np.maximum(1 - f["vac_car"], m)).clip(upper=1.0)
    adj_tgt = (f["ew_target_share"] * np.maximum(1 - f["ret_tgt"], m) / np.maximum(1 - f["vac_tgt"], m)).clip(upper=1.0)
    if kind == "td":
        f["xtd_ret"] = f["implied"] / nv.POINTS_PER_TD * (nv.RUSH_TD_SHARE * adj_car + (1 - nv.RUSH_TD_SHARE) * adj_tgt)
        f["log_xtd_ret"] = np.log(f["xtd_ret"] + 0.01)
    else:
        f["x_rush_ret"] = f["implied"] * adj_car
        f["x_rec_ret"] = f["implied"] * adj_tgt
    return f.drop(columns=["own_car", "own_tgt"])


def build():
    games, lines, frame, state = pd_.load_core()
    ret = returning(games, lines, nd.load_injuries())
    f = add_returning(frame, ret, "td")
    pf = add_returning(pd_.yards_frame(games, state), ret, "yards")
    return games, f, pf, ret


# ---------------------------------------------------------------- the run

def masks(frame, ret):
    heavy = ((frame["ret_car_pos"] + frame["ret_tgt_pos"]) >= HEAVY).to_numpy()
    by = {}
    for why in ("A", "B"):
        tg = set(zip(ret.loc[ret["why"] == why, "game_id"], ret.loc[ret["why"] == why, "team"]))
        by[f"team_games_with_{why}"] = np.array([k in tg for k in zip(frame["game_id"], frame["team"])])
    return {"heavy_returned_at_position": heavy, "any_returning": ((frame["ret_car"] + frame["ret_tgt"]) > 0).to_numpy(),
            **by}


def run(dry=False):
    t0 = time.time()
    games, f, pf, ret = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
           "features": {"T": RET_TD, "R": RET_YARDS, "C": RET_YARDS}, "checks": {}}
    pb_td, chk = pd_.td_baseline(f)
    out["checks"]["td_baseline"] = chk
    pc_td = pd_.td_walk(f, list(nt.FEATURES) + RET_TD)
    yards = {}
    for name, stat in YARD.items():
        pb, chk = pd_.yards_baseline(pf, stat)
        out["checks"][f"{stat}_baseline"] = chk
        yards[name] = (stat, pb, pd_.yards_walk(pf, stat, npr.ridge_columns(stat) + RET_YARDS))
    if dry:
        kinds = {"rush": "NFL rushing yards MAE", "rec": "NFL receiving yards MAE"}
        dr = {"T": pd_.td_dry_run(f, pb_td, pc_td, CUT, Z)}
        dr.update({k: pd_.yards_dry_run(pf, s, b, c, CUT, Z, kinds[s]) for k, (s, b, c) in yards.items()})
        dr["checks"] = out["checks"]
        dr["returning_rows"] = int((pd.to_datetime(ret["game_id"].map(games.set_index("game_id")["kickoff"]),
                                                   utc=True) < CUT).sum())
        dr["seconds"] = round(time.time() - t0, 1)
        return dr
    if out["checks"]["td_baseline"]["ok"]:
        r, _ = pd_.score_td(f, pb_td, pc_td, CUT, Z, masks(f, ret))
        r["scored"] = True
        out["T"] = r
    else:
        out["T"] = {"scored": False, "checks": out["checks"]["td_baseline"]}
    for name, (stat, pb, pc) in yards.items():
        if not out["checks"][f"{stat}_baseline"]["ok"]:
            out[name] = {"scored": False, "checks": out["checks"][f"{stat}_baseline"]}
            continue
        r, _ = pd_.score_yards(pf, stat, pb, pc, CUT, Z, masks(pf, ret))
        r["scored"] = True
        out[name] = r
    kick = pd.to_datetime(ret["game_id"].map(games.set_index("game_id")["kickoff"]), utc=True)
    r = ret[kick < CUT]
    out["returning"] = {"rows": int(len(r)), "by_why": r["why"].value_counts().to_dict(),
                        "k": {str(k): int(n) for k, n in r["k"].clip(upper=5).value_counts().sort_index().items()}}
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
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "returning_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "returning_test")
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
