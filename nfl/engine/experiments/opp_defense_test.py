"""The opponent's defensive starters out (A1-13), in the touchdown and yards
models. Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
error or log loss of a model that reads these features.

  The question. The props models see the opponent only as the two teams'
  implied points. Those price how much a team scores, not which position
  gains when a cornerback or a linebacker is out. The same "who is out"
  idea passed for a player's own teammates (vacated_usage_test.py). Does
  the opponent's missing defensive playing time help?

  What was seen before. Nothing measured here. Nothing below was tuned:
  the weights are nfl_vacated's (0.25 per game, 0.5 kept into a new
  season, 0.75 per game missed).

  The out list. A defender of the opponent listed Out or Doubtful on this
  game's final injury report (nfl_data.load_injuries; team codes OAK, SD,
  STL read as LV, LAC, LA), matched to the defensive snap counts
  (nfl_data.load_def_snaps, 2013 on) through nfl_data's player-id map (pfr
  id to gsis id). The approved idea also counts "a reserve list the week
  before": not done - the weekly roster history holds offensive positions
  only, and its reserve status failed its timing audit for 2013-2015
  (reserve_audit.py).

  The weight of an out defender. His defensive snap share, weighted over
  his games for any team at 0.25 per game (weights x 0.5 at a new season),
  times 0.75^k with k his team's games since his last game for it; he
  counts only if that last game was for this opponent in season S or
  S - 1. Groups: DB (CB, S, FS, SS, DB) and front seven (DE, DT, NT, DL,
  LB, OLB, ILB, MLB), by his latest snap-count position.

  The features, for a player of the team the defence faces:
    opp_out_db, opp_out_f7   the summed weights of the two groups
    opp_db_x_tgt   opp_out_db x his weighted target share (ew_target_share)
    opp_f7_x_car   opp_out_f7 x his weighted carry share (ew_carry_share)
  with the shares as his own model carries them (nfl_td's for touchdowns,
  nfl_props' for yards).

  The candidates, a family of three (props_design.py, the vacated design),
  each against the shipped model refitted (it must equal nfl_td's or
  nfl_props' walk-forward on every row to 1e-6, or nothing is scored):
    T  touchdowns  nfl_td.FEATURES + the four
    R  rushing     nfl_props.ridge_columns("rush") + the four
    C  receiving   nfl_props.ridge_columns("rec") + the four
  (on top of what is shipped at registration: B1-06, B1-08, B1-09, B1-16.)
  The approver's "choose on 2014-19, confirm on 2020-25" has no choice to
  make here (one form, written above); "ship only if it improves in both
  periods" is the rule's part (b), which also asks it of 2026 alone.

  The rows. Seasons 2014-2026, labelled, kickoff before 2026-12-23T00:00Z:
  every nfl_td row for T, the rows nfl_props measures rushing and receiving
  on for R and C. The input files and props_design.py are hashed into
  opp_defense_test_plan.sha256 at registration and main() refuses to run if
  any has moved.

  The rule: a candidate passes only if BOTH
    (a) pooled 2014-2026: mean + z x SE(game) < 0, z = 2.3940, the
        two-sided 1 - 0.05/3 normal quantile (the family of three);
    (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and 2026 alone.
  Each candidate that passes ships into its own model in a separate change.
  This test changes nothing live.

  Secondary, reported and never a reason to ship: each season, by
  position; the rows facing a defence with opp_out_db of 1 or more (a full
  starter's share of DB time missing) and with opp_out_f7 of 1 or more.

  Smallest detectable effect (G1-03: from --dry-run, props_design's
  predictors, which read no judged outcome; 80% power at z = 2.3940):
    T  0.00010 log loss (predicted SE 0.00003, 84728 rows in 3519
       games); the typical past effect of this kind is 0.00035: this test
       can see it.
    R  0.0125 yards (predicted SE 0.0039, 25390 rows in 3519 games); the
       typical past effect of this kind is 0.04786: this test can see it.
    C  0.0062 yards (predicted SE 0.0019, 53463 rows in 3519 games); the
       typical past effect of this kind is 0.01887: this test can see it.
    The yards figures assume the null (outcomes centred on the baseline,
    2013's residuals drawn by fifth of the projection). The dry run's
    coverage (no outcome): 35% of the 84,728 touchdown rows face a
    defence with some DB time out, 42% some front-seven time; 3,641 and
    3,195 rows face a full starter's share or more.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in opp_defense_test_plan.sha256 and main() refuses
to run if it moves.

  * Registered 8f75b7a, 2026-12-23 (sha256 eee6e564fdcb...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (opp_defense_test.json). The three baselines
    equalled the shipped models on every row (gap 0.0).
  * NONE PASSES; every arm is worse pooled:
      T  touchdowns  log loss +0.000073 (SE 0.000031, bound +0.000146).
      R  rushing     MAE +0.003 yards (SE 0.0038, bound +0.012).
      C  receiving   MAE +0.004 yards (SE 0.0021, bound +0.009).
    VERDICT: nothing ships. Each arm could see an effect well under the
    yardstick of its kind, so the opponent's missing defenders add nothing
    the implied points do not already carry. Even the rows facing a full
    starter's share of DB time out were worse for receiving (+0.045 yards,
    2,273 rows).

    python nfl/engine/experiments/opp_defense_test.py [--dry-run | --register]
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

PLAN_FILE = Path(__file__).with_name("opp_defense_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
Z = 2.3940
CANDIDATES = ("T", "R", "C")
YARD = {"R": "rush", "C": "rec"}
DB = ("CB", "S", "FS", "SS", "DB")
F7 = ("DE", "DT", "NT", "DL", "LB", "OLB", "ILB", "MLB")
DECAY, KEEP_SEASON, KEEP_MISSED = 0.25, 0.5, 0.75
OUT_STATUSES = ("Out", "Doubtful")
OPP = ["opp_out_db", "opp_out_f7", "opp_db_x_tgt", "opp_f7_x_car"]
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES, "def_snaps": nd.DEF_SNAPS,
          "approach": nd.DATA / "approach.csv.gz", "approach_players": nd.DATA / "approach_players.csv.gz",
          "props_design": pd_.HERE}


# ---------------------------------------------------------------- the features

class _Def:
    __slots__ = ("v", "w", "season", "team", "team_game", "last_season", "group")

    def __init__(self):
        self.v = self.w = 0.0
        self.season = self.team = self.last_season = self.group = None
        self.team_game = 0


def out_lists(injuries, player_ids):
    """{(season, week, team): [gsis ids]} listed Out or Doubtful."""
    i = injuries.dropna(subset=["gsis_id"]).copy()
    i = i[i["report_status"].isin(OUT_STATUSES)]
    i["team"] = i["team"].replace(nv.TEAM_CODES)
    out = {}
    for s, w, t, j in zip(i["season"].astype(int), i["week"].astype(int), i["team"], i["gsis_id"]):
        lst = out.setdefault((s, w, t), [])
        if j not in lst:
            lst.append(j)
    return out


def defense_out(games, def_snaps, injuries, player_ids):
    """{(game_id, defence team): (db weight, front-seven weight)} for every
    game (upcoming ones too), each read before the game is folded."""
    ids = player_ids.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"]
    d = def_snaps.copy()
    d["gsis_id"] = d["pfr_player_id"].map(ids)
    d = d.dropna(subset=["gsis_id"])
    d["team"] = d["team"].replace(nv.TEAM_CODES)
    by_game = {g: x for g, x in d.groupby("game_id", sort=False)}
    outs = out_lists(injuries, player_ids)
    players, team_games, rows = {}, {}, {}
    for g in games.itertuples(index=False):
        for t in (g.home, g.away):
            db = f7 = 0.0
            for j in outs.get((int(g.season), int(g.week), t), ()):
                pl = players.get(j)
                if pl is None or pl.team != t or pl.last_season is None or pl.last_season < g.season - 1:
                    continue
                k = team_games.get(t, 0) - pl.team_game
                wgt = pl.v * KEEP_MISSED ** max(k, 0)
                if pl.group == "DB":
                    db += wgt
                elif pl.group == "F7":
                    f7 += wgt
            rows[(g.game_id, t)] = (db, f7)
        if not bool(g.played):
            continue
        x = by_game.get(g.game_id)
        for t in (g.home, g.away):
            team_games[t] = team_games.get(t, 0) + 1
        if x is None:
            continue
        for j, t, pos, pct in zip(x["gsis_id"], x["team"], x["position"], x["defense_pct"]):
            if not (pct == pct) or pct <= 0:
                continue
            pl = players.get(j)
            if pl is None:
                pl = players[j] = _Def()
            if pl.season is not None and pl.season != g.season:
                pl.w *= KEEP_SEASON
            pl.season = g.season
            pl.w = (1 - DECAY) * pl.w + DECAY
            pl.v += (DECAY / pl.w) * (float(pct) - pl.v)
            pl.team, pl.last_season = t, g.season
            pl.team_game = team_games.get(t, 0)
            pl.group = "DB" if pos in DB else "F7" if pos in F7 else pl.group
    return rows


def add_opp(frame, rows):
    """`frame` (game_id, opponent, ew shares) with OPP."""
    f = frame.copy()
    v = np.array([rows.get((g, o), (0.0, 0.0)) for g, o in zip(f["game_id"], f["opponent"])], float).reshape(-1, 2)
    f["opp_out_db"], f["opp_out_f7"] = v[:, 0], v[:, 1]
    f["opp_db_x_tgt"] = f["opp_out_db"] * f["ew_target_share"].astype(float)
    f["opp_f7_x_car"] = f["opp_out_f7"] * f["ew_carry_share"].astype(float)
    return f


def build():
    games, lines, frame, state = pd_.load_core()
    rows = defense_out(games, nd.load_def_snaps(), nd.load_injuries(), nd.load_player_ids())
    pf = npr.build(games, npr.load_lines(), listed=state["listed"], last=state["last_table"])
    return games, add_opp(frame, rows), add_opp(pf, rows)


# ---------------------------------------------------------------- the run

def masks(frame):
    return {"opp_out_db_1_plus": (frame["opp_out_db"] >= 1).to_numpy(),
            "opp_out_f7_1_plus": (frame["opp_out_f7"] >= 1).to_numpy()}


def run(dry=False):
    t0 = time.time()
    games, f, pf = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
           "features": OPP, "checks": {}}
    pb_td, chk = pd_.td_baseline(f)
    out["checks"]["td_baseline"] = chk
    pc_td = pd_.td_walk(f, list(nt.FEATURES) + OPP)
    yards = {}
    for name, stat in YARD.items():
        pb, chk = pd_.yards_baseline(pf, stat)
        out["checks"][f"{stat}_baseline"] = chk
        yards[name] = (stat, pb, pd_.yards_walk(pf, stat, npr.ridge_columns(stat) + OPP))
    m = (f["season"] >= 2014) & (pd.to_datetime(f["kickoff"], utc=True) < CUT)
    out["coverage"] = {"rows": int(m.sum()), "db_any": float((f.loc[m, "opp_out_db"] > 0).mean()),
                       "f7_any": float((f.loc[m, "opp_out_f7"] > 0).mean()),
                       "db_1_plus": int((f.loc[m, "opp_out_db"] >= 1).sum()),
                       "f7_1_plus": int((f.loc[m, "opp_out_f7"] >= 1).sum())}
    if dry:
        kinds = {"rush": "NFL rushing yards MAE", "rec": "NFL receiving yards MAE"}
        dr = {"T": pd_.td_dry_run(f, pb_td, pc_td, CUT, Z)}
        dr.update({k: pd_.yards_dry_run(pf, s, b, c, CUT, Z, kinds[s]) for k, (s, b, c) in yards.items()})
        dr["checks"], dr["coverage"] = out["checks"], out["coverage"]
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
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "opp_defense_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "opp_defense_test")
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
