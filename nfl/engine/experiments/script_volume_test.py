"""Spread-driven team volume x the player's share (B1-13), in the yards
models. Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
error of a model that reads these features.

  The question. The yards models multiply a player's shares only by his
  team's implied points, which mixes "a high-scoring game" with "a game
  his team will lead". Favourites run more and underdogs throw more. Does
  the team's expected run/pass mix, from the lines and its own habit,
  times the player's share, help?

  What was seen before. Nothing measured here. Nothing below was tuned:
  the weights are nfl_td's (0.25 per game, 0.5 kept into a new season).
  The opponent's tendencies and pace, which failed before, are left out.
  Before registering, stage 1 alone was checked on volumes (no yards):
  over 2014-2026 its expected runs correlate 0.25 with the game's designed
  runs, its expected dropbacks 0.23 with the dropbacks.

  Stage 1, the team's expected volume, walk-forward by season S: two
  least-squares lines fitted on every team-game of 2006 to S - 1
  (nfl_approach's approach.csv.gz; regular season and playoffs):
    designed runs (rush_plays) and dropbacks (pass_plays), each on
      margin = implied - opp_implied, total = implied + opp_implied, home,
      and proe, the team's shrunk weighted neutral-situation pass rate over
      expected (neutral_proe) before the game,
  with implied and opp_implied nfl_td.implied_points of the closing total
  and spread (its default where a line is missing), exactly as nfl_props'
  rows carry them. proe = sum(0.75^k x neutral_proe) / (sum(0.75^k) + 2)
  over the team's earlier games with a neutral_proe, k games back, every
  weight x 0.5 at a new season (2 pseudo-games at 0: the shrinkage).
  The season S lines give E[runs] and E[dropbacks] for every team-game of
  season S, read from the row's own margin, total, home and proe.

  Stage 2, the features (square roots, as nfl_props gives the ridge
  x_rush and x_rec, because its target is on that scale):
    rt_x_rush_vol = sqrt(ew_carry_share x E[runs])       rushing rows
    rt_x_rec_vol  = sqrt(ew_target_share x E[dropbacks]) receiving rows
    rt_pass_vol   = sqrt(E[dropbacks])                   passing rows (QB)

  The candidates, a family of three (props_design.py, the vacated design),
  each against the shipped model refitted (it must equal nfl_props'
  walk-forward on every row to 1e-6, or nothing is scored):
    R  rushing    nfl_props.ridge_columns("rush") + rt_x_rush_vol
    C  receiving  nfl_props.ridge_columns("rec")  + rt_x_rec_vol
    P  passing    nfl_props.ridge_columns("pass") + rt_pass_vol
  (on top of what is shipped at registration.)

  The rows. Seasons 2014-2026, labelled, kickoff before 2026-12-23T00:00Z,
  the rows nfl_props measures each stat on. The input files and
  props_design.py are hashed into script_volume_test_plan.sha256 at
  registration and main() refuses to run if any has moved.

  The rule: a candidate passes only if BOTH
    (a) pooled 2014-2026: mean + z x SE(game) < 0, z = 2.3940, the
        two-sided 1 - 0.05/3 normal quantile (the family of three);
    (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and 2026 alone.
  Each candidate that passes ships into its own model in a separate change.
  This test changes nothing live.

  Secondary, reported and never a reason to ship: each season, by
  position; the rows whose game had a spread of 7 or more either way
  (|margin| >= 7).

  Smallest detectable effect (G1-03: from --dry-run, props_design's
  predictors, which read no judged outcome; 80% power at z = 2.3940):
    R  0.0066 yards (predicted SE 0.0021, 25390 rows in 3519 games); the
       typical past effect of this kind is 0.02469: this test can see it.
    C  0.0037 yards (predicted SE 0.0011, 53463 rows in 3519 games); the
       typical past effect of this kind is 0.01002: this test can see it.
    P  0.1945 yards (predicted SE 0.0601, 7038 rows in 3519 games); no
       yardstick for 'NFL passing yards MAE' (fewer than 3 past effects).
    The yards figures assume the null (outcomes centred on the baseline,
    2013's residuals drawn by fifth of the projection). Passing has no
    yardstick yet (fewer than three past effects of its kind); its arm
    is reported as measured.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in script_volume_test_plan.sha256 and main() refuses
to run if it moves.

  * Registered 8bbeb7c, 2026-12-23 (sha256 663b0ca4968b...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (script_volume_test.json). The three
    baselines equalled the shipped models on every row (gap 0.0).
  * NONE PASSES:
      R  rushing    MAE +0.0023 yards (SE 0.0020, bound +0.0071). FAIL.
      C  receiving  MAE -0.0007 yards (SE 0.0012, bound +0.0022); 2014-19
                    +0.0005, 2026 +0.0071. FAIL.
      P  passing    MAE -0.026 yards (SE 0.061, bound +0.119); 2014-19
                    +0.091. FAIL.
    VERDICT: nothing ships. Rushing and receiving could each see a
    quarter or less of their yardstick and saw nothing; implied points
    and the player's own volume already carry the game script. Games with
    a spread of 7 or more were no different (rushing +0.0045, receiving
    -0.0012 yards).

    python nfl/engine/experiments/script_volume_test.py [--dry-run | --register]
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

PLAN_FILE = Path(__file__).with_name("script_volume_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
Z = 2.3940
CANDIDATES = ("R", "C", "P")
ARMS = {"R": ("rush", "rt_x_rush_vol"), "C": ("rec", "rt_x_rec_vol"), "P": ("pass", "rt_pass_vol")}
FROM = 2006
DECAY, KEEP_SEASON, PSEUDO = 0.25, 0.5, 2.0
APPROACH = nd.DATA / "approach.csv.gz"
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES, "approach": APPROACH,
          "approach_players": nd.DATA / "approach_players.csv.gz", "props_design": pd_.HERE}


# ---------------------------------------------------------------- stage 1

def team_games(games, approach):
    """One row per (game, team) of every game: margin, total, home, proe
    (read before the game), and the game's runs and dropbacks if played."""
    a = approach.copy()
    a["team"] = a["team"].replace(nv.TEAM_CODES)
    a = {(g, t): (r, d, x) for g, t, r, d, x in zip(a["game_id"], a["team"], a["rush_plays"], a["pass_plays"],
                                                    a["neutral_proe"])}
    g = games.sort_values("kickoff", kind="stable")
    state, rows = {}, []
    for r in g.itertuples(index=False):
        for team, home in ((r.home, True), (r.away, False)):
            s, n, season = state.get(team, (0.0, 0.0, None))
            if season is not None and season != r.season:
                s, n = s * KEEP_SEASON, n * KEEP_SEASON
            imp = nt.implied_points(r.total_line, r.spread_line, home)
            opp = nt.implied_points(r.total_line, r.spread_line, not home)
            got = a.get((r.game_id, team))
            rows.append({"game_id": r.game_id, "team": team, "season": int(r.season),
                         "margin": imp - opp, "total": imp + opp, "home": float(home),
                         "proe": s / (n + PSEUDO),
                         "runs": float(got[0]) if got is not None else np.nan,
                         "dropbacks": float(got[1]) if got is not None else np.nan})
            if got is not None and got[2] == got[2]:
                s, n = (1 - DECAY) * s + float(got[2]), (1 - DECAY) * n + 1.0
            state[team] = (s, n, r.season)
    return pd.DataFrame(rows)


X1 = ["margin", "total", "home", "proe"]


def expected_volume(tg):
    """E[runs] and E[dropbacks] per (game, team), season S from lines fitted
    on FROM to S - 1."""
    out = tg[["game_id", "team"]].copy()
    out["e_runs"] = out["e_dropbacks"] = np.nan
    for season in sorted(tg["season"].unique()):
        if season <= FROM:
            continue
        tr = tg[tg["season"].between(FROM, season - 1)].dropna(subset=["runs", "dropbacks"])
        A = np.column_stack([np.ones(len(tr)), tr[X1].to_numpy(float)])
        m = (tg["season"] == season).to_numpy()
        B = np.column_stack([np.ones(m.sum()), tg.loc[m, X1].to_numpy(float)])
        for y, col in (("runs", "e_runs"), ("dropbacks", "e_dropbacks")):
            beta = np.linalg.lstsq(A, tr[y].to_numpy(float), rcond=None)[0]
            out.loc[m, col] = B @ beta
    return out


def add_volume(pf, vol):
    f = pf.merge(vol, on=["game_id", "team"], how="left", validate="many_to_one")
    f.index = pf.index
    f["rt_x_rush_vol"] = np.sqrt((f["ew_carry_share"] * f["e_runs"]).clip(lower=0))
    f["rt_x_rec_vol"] = np.sqrt((f["ew_target_share"] * f["e_dropbacks"]).clip(lower=0))
    f["rt_pass_vol"] = np.sqrt(f["e_dropbacks"].clip(lower=0))
    return f


def build():
    games, lines, frame, state = pd_.load_core()
    pf = npr.build(games, npr.load_lines(), listed=state["listed"], last=state["last_table"])
    tg = team_games(games, pd.read_csv(APPROACH))
    return add_volume(pf, expected_volume(tg)), tg


# ---------------------------------------------------------------- the run

def masks(frame):
    return {"spread_7_plus": ((frame["implied"] - frame["opp_implied"]).abs() >= 7).to_numpy()}


def run(dry=False):
    t0 = time.time()
    pf, tg = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
           "checks": {}}
    m = (pf["season"] >= 2014) & (pd.to_datetime(pf["kickoff"], utc=True) < CUT)
    out["coverage"] = {"rows": int(m.sum()),
                       "missing_volume": int(pf.loc[m, ["e_runs", "e_dropbacks"]].isna().any(axis=1).sum())}
    arms = {}
    for name, (stat, col) in ARMS.items():
        pb, chk = pd_.yards_baseline(pf, stat)
        out["checks"][f"{stat}_baseline"] = chk
        arms[name] = (stat, pb, pd_.yards_walk(pf, stat, npr.ridge_columns(stat) + [col]))
    if dry:
        kinds = {"rush": "NFL rushing yards MAE", "rec": "NFL receiving yards MAE", "pass": "NFL passing yards MAE"}
        dr = {k: pd_.yards_dry_run(pf, s, b, c, CUT, Z, kinds[s]) for k, (s, b, c) in arms.items()}
        dr["checks"], dr["coverage"] = out["checks"], out["coverage"]
        dr["seconds"] = round(time.time() - t0, 1)
        return dr
    for name, (stat, pb, pc) in arms.items():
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
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "script_volume_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "script_volume_test")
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
