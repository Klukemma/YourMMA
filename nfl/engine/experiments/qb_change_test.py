"""Quarterback-change awareness for who gets the volume (B1-15), in the
touchdown and yards models. Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
error or log loss of a model that reads these features.

  The question. When the starting quarterback changes, the market lowers
  the team's implied points, but not who gets the ball: receivers and backs
  are moved by the same amount, though a weaker passer hurts receivers more
  and a running quarterback takes carries from the backs. Do distribution
  terms help? The level is left to the market.

  What was seen before. Nothing measured here. Nothing below was tuned: the
  weights are nfl_td's (0.25 per game, 0.5 kept into a new season).

  The starter. nfl_features' starter of each game (build_with_state: the
  schedule's starting quarterback, the one known at kickoff; never the
  passer with the most snaps), its quarterback rating as of kickoff
  (home_qb_rating / away_qb_rating) and its change flag (home_qb_change /
  away_qb_change: a starter other than the team's previous one).

  The features, for a row of a non-quarterback (0 on a quarterback's row):
    qbc_rb, qbc_wr, qbc_te   the team's change flag x his position (RB with
                             FB, WR, TE)
    qb_delta    the starter's rating minus his own weighted mean (0.25 per
                game, x 0.5 at a new season) of his team's starters'
                ratings in his earlier games (nfl_td rows of played games);
                0 with no earlier game
    qb_run_rb, qb_run_wr, qb_run_te   the starter's weighted carry share as
                nfl_td carries it into the game (ew_carry_share on the
                starter's nfl_td row of this game; 0 if he has none) x his
                position

  The candidates, a family of three (props_design.py, the vacated design),
  each against the shipped model refitted (it must equal nfl_td's or
  nfl_props' walk-forward on every row to 1e-6, or nothing is scored):
    T  touchdowns  nfl_td.FEATURES + the seven
    R  rushing     nfl_props.ridge_columns("rush") + the seven
    C  receiving   nfl_props.ridge_columns("rec") + the seven
  (on top of what is shipped at registration.)

  The rows. Seasons 2014-2026, labelled, kickoff before 2026-12-23T00:00Z:
  every nfl_td row for T, the rows nfl_props measures rushing and receiving
  on for R and C. The input files and props_design.py are hashed into
  qb_change_test_plan.sha256 at registration and main() refuses to run if
  any has moved.

  The rule: a candidate passes only if BOTH
    (a) pooled 2014-2026: mean + z x SE(game) < 0, z = 2.3940, the
        two-sided 1 - 0.05/3 normal quantile (the family of three);
    (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and 2026 alone.
  Each candidate that passes ships into its own model in a separate change.
  This test changes nothing live.

  Secondary, reported and never a reason to ship: the share of team-games
  with a change; each season, by position; the rows with a change, by
  position.

  Smallest detectable effect (G1-03: from --dry-run, props_design's
  predictors, which read no judged outcome; 80% power at z = 2.3940):
    T  0.00024 log loss (predicted SE 0.00007, 84728 rows in 3519
       games); the typical past effect of this kind is 0.00035: this test
       can see it.
    R  0.0176 yards (predicted SE 0.0054, 25390 rows in 3519 games); the
       typical past effect of this kind is 0.03628: this test can see it.
    C  0.0130 yards (predicted SE 0.0040, 53463 rows in 3519 games); the
       typical past effect of this kind is 0.01024: underpowered, a fail is
       not evidence of no effect.
    The yards figures assume the null (outcomes centred on the baseline,
    2013's residuals drawn by fifth of the projection). Coverage, from
    the dry run (no outcome): 841 of 7,038 team-games of 2014-2026
    (11.9%) had a change of starter.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in qb_change_test_plan.sha256 and main() refuses to
run if it moves.

  * Registered 08ff64a, 2026-12-23 (sha256 1d8ae0d2badb...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (qb_change_test.json). The three baselines
    equalled the shipped models on every row (gap 0.0). 841 of 7,038
    team-games (11.9%) had a change of starter.
  * NONE PASSES:
      T  touchdowns  log loss +0.000161 (SE 0.000071, bound +0.000332);
                     worse in every period. FAIL.
      R  rushing     MAE -0.003 yards (SE 0.0055, bound +0.0096); 2014-19
                     +0.003, 2026 +0.021. FAIL.
      C  receiving   MAE -0.009 yards (SE 0.0040, bound +0.0002); every
                     period below 0 but the pooled bound is not. FAIL.
    VERDICT: nothing ships. Receiving came closest (tight ends after a
    change -0.056 yards, 1,495 rows); with the plan's underpowered
    receiving arm (it could see 0.013 yards) this fail is not evidence of
    no effect there.

    python nfl/engine/experiments/qb_change_test.py [--dry-run | --register]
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
import nfl_features as nf  # noqa: E402
import nfl_model as nm     # noqa: E402
import nfl_props as npr    # noqa: E402
import nfl_td as nt        # noqa: E402
import props_design as pd_  # noqa: E402

PLAN_FILE = Path(__file__).with_name("qb_change_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
Z = 2.3940
CANDIDATES = ("T", "R", "C")
YARD = {"R": "rush", "C": "rec"}
DECAY, KEEP_SEASON = 0.25, 0.5
GROUP = {"RB": "rb", "FB": "rb", "WR": "wr", "TE": "te"}
QBC = ["qbc_rb", "qbc_wr", "qbc_te", "qb_delta", "qb_run_rb", "qb_run_wr", "qb_run_te"]
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES, "team_games": nd.DATA / "team_games.csv.gz",
          "qb_games": nd.DATA / "qb_games.csv.gz",
          "approach": nd.DATA / "approach.csv.gz", "approach_players": nd.DATA / "approach_players.csv.gz",
          "props_design": pd_.HERE}


# ---------------------------------------------------------------- the features

def starters(games):
    """{(game_id, team): (starter gsis id or None, rating, change flag)}."""
    feat = nf.build_with_state(games, nd.load_team_games(), nd.load_qb_games(), nm.ELO)[0]
    teams = games.set_index("game_id")[["home", "away"]]
    out = {}
    for gid, hq, aq, hr, ar, hc, ac in zip(feat["game_id"], feat["home_qb_used"], feat["away_qb_used"],
                                           feat["home_qb_rating"], feat["away_qb_rating"],
                                           feat["home_qb_change"], feat["away_qb_change"]):
        if gid not in teams.index:
            continue
        h, a = teams.loc[gid, "home"], teams.loc[gid, "away"]
        out[(gid, h)] = (hq if isinstance(hq, str) else None, float(hr), int(hc))
        out[(gid, a)] = (aq if isinstance(aq, str) else None, float(ar), int(ac))
    return out


def qb_table(games, td_frame, st):
    """{(game_id, gsis_id): (rating, change, delta, run share)} for every
    nfl_td row, each read before its game is folded."""
    run = td_frame.set_index(["game_id", "gsis_id"])["ew_carry_share"]
    run = run[~run.index.duplicated()].to_dict()
    by_game = {g: list(zip(x["gsis_id"], x["team"])) for g, x in td_frame.groupby("game_id", sort=False)}
    ew, out = {}, {}
    for g in games.itertuples(index=False):
        rows = by_game.get(g.game_id)
        if not rows:
            continue
        for j, t in rows:
            q, rating, change = st.get((g.game_id, t), (None, np.nan, 0))
            e = ew.get(j)
            delta = rating - e[0] if e is not None and e[1] > 0 and rating == rating else 0.0
            out[(g.game_id, j)] = (rating, change, delta, float(run.get((g.game_id, q), 0.0)) if q else 0.0)
        if not bool(g.played):
            continue
        for j, t in rows:
            q, rating, _ = st.get((g.game_id, t), (None, np.nan, 0))
            if not (rating == rating):
                continue
            v, w, s = ew.get(j, (0.0, 0.0, None))
            if s is not None and s != g.season:
                w *= KEEP_SEASON
            w = (1 - DECAY) * w + DECAY
            v += (DECAY / w) * (rating - v)
            ew[j] = (v, w, g.season)
    return out


def add_qbc(frame, table):
    f = frame.copy()
    got = np.array([table.get(k, (np.nan, 0, 0.0, 0.0)) for k in zip(f["game_id"], f["gsis_id"])],
                   float).reshape(-1, 4)
    grp = f["position"].map(GROUP)
    for g in ("rb", "wr", "te"):
        m = (grp == g).to_numpy().astype(float)
        f[f"qbc_{g}"] = got[:, 1] * m
        f[f"qb_run_{g}"] = got[:, 3] * m
    nonqb = grp.notna().to_numpy().astype(float)
    f["qb_delta"] = np.nan_to_num(got[:, 2]) * nonqb
    f["_change"] = got[:, 1]
    return f


def build():
    games, lines, frame, state = pd_.load_core()
    st = starters(games)
    table = qb_table(games, frame, st)
    pf = npr.build(games, npr.load_lines(), listed=state["listed"], last=state["last_table"])
    return games, add_qbc(frame, table), add_qbc(pf, table), st


# ---------------------------------------------------------------- the run

def masks(frame):
    ch = frame["_change"].to_numpy() == 1
    return {"qb_change": ch, **{f"qb_change_{p}": ch & (frame["position"] == p).to_numpy() for p in ("RB", "WR", "TE")}}


def coverage(games, st):
    g = games[(games["season"] >= 2014) & games["played"].astype(bool)
              & (pd.to_datetime(games["kickoff"], utc=True) < CUT)]
    flags = [st.get((gid, t), (None, 0, 0))[2] for gid, h, a in zip(g["game_id"], g["home"], g["away"]) for t in (h, a)]
    return {"team_games": len(flags), "with_change": int(sum(flags)),
            "share": float(np.mean(flags)) if flags else None}


def run(dry=False):
    t0 = time.time()
    games, f, pf, st = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
           "features": QBC, "checks": {}, "coverage": coverage(games, st)}
    pb_td, chk = pd_.td_baseline(f)
    out["checks"]["td_baseline"] = chk
    pc_td = pd_.td_walk(f, list(nt.FEATURES) + QBC)
    yards = {}
    for name, stat in YARD.items():
        pb, chk = pd_.yards_baseline(pf, stat)
        out["checks"][f"{stat}_baseline"] = chk
        yards[name] = (stat, pb, pd_.yards_walk(pf, stat, npr.ridge_columns(stat) + QBC))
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
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "qb_change_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "qb_change_test")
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
