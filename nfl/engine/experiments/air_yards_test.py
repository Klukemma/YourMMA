"""Air-yards share and target depth for receiving and passing yards
(B1-20). Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
error of a model that reads these features.

  The question. Receiving yards are targets x catch rate x (depth + run
  after the catch). The yards models know targets and yards per target but
  not how far downfield a player is thrown to, or what he does after the
  catch. The weekly player stats carry both (air yards, yards after catch);
  nfl_data now keeps them (player_air.csv.gz, sync-props-data, from the
  nflverse stats_player_week columns receiving_air_yards,
  receiving_yards_after_catch, passing_air_yards). Does depth help?

  What was seen before. No error of any model. Coverage only: the league's
  receiving air yards per target were 7.2, 5.4 and 3.2 in 2006-2008 against
  8.3-8.7 in 2009-2013 (passing air yards per attempt 8.2-8.7 throughout),
  so receiving air yards are incomplete before 2009 and the features start
  there. The approver's size guess:
  around the shipped who-else-is-out feature's -0.05 yards. Nothing below
  was tuned: the decays and the prior weight are nfl_props' own
  (PropsParams: 0.25 and 0.10 for weighted means, 0.5 kept into a new
  season, 0.05 per game and 40 pseudo-targets for an efficiency).

  The features, read before each game from every earlier game from 2009 on
  (nfl_data.load_player_air joined to
  load_player_games on game and player; a missing value counts 0; games in
  nfl_data's schedule order, folded once played):
    ew_air_share, sw_air_share  his share of his team's receiving air yards
               in a game (the team's sum over its players' lines; a game
               whose team sum is not above 0 is skipped), weighted at 0.25
               and 0.10, the weights times 0.5 at a new season; 0 with no
               such game
    adot       his air yards per target: (A + 40 x prior) / (T + 40), with A
               and T his air yards and targets, each game's added after
               the sums are multiplied by 0.95; prior: his position's air
               yards per target in 2009-2012
    yac_per_rec his yards after the catch per reception, the same way
               (prior: his position's 2009-2012 rate)
    team_adot  his team's passing air yards per pass attempt in a game,
               weighted at 0.25 with 0.5 kept at a new season (prior, with
               no game: the league's 2009-2012 rate)
    qb_adot    the player's own passing air yards per attempt, as adot
               (prior: the league's 2009-2012 rate for quarterbacks)
  Position: the player's latest box-score position (RB, FB, WR, TE; any
  other reads the overall rate).

  The candidates, a family of two (props_design.py, the vacated design),
  each against the shipped model refitted (it must equal nfl_props'
  walk-forward on every row to 1e-6, or nothing is scored):
    C  receiving  nfl_props.ridge_columns("rec") + ew_air_share,
                  sw_air_share, adot, yac_per_rec
    P  passing    nfl_props.ridge_columns("pass") + team_adot, qb_adot
  ("on top of whatever is shipped then": receiving reads B1-09's last-game
  columns; the receiving projection's median map (B1-11) is applied after
  the model and is not part of this comparison, which is of the model's
  own projection.)

  The rows. Seasons 2014-2026, labelled, kickoff before 2026-12-23T00:00Z:
  the rows nfl_props measures receiving and passing on. The input files and
  props_design.py are hashed into air_yards_test_plan.sha256 at
  registration and main() refuses to run if any has moved.

  The rule: a candidate passes only if BOTH
    (a) pooled 2014-2026: mean + z x SE(game) < 0, z = 2.2414, the
        two-sided 1 - 0.05/2 normal quantile (the family of two);
    (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and 2026 alone.
  Each candidate that passes ships into its own model in a separate change
  that reproduces these features on the same rows. This test changes
  nothing live.

  Secondary, reported and never a reason to ship: each season, by
  position; the rows projected 60 yards or more (receiving) and 250 or
  more (passing), with their over-shares.

  Smallest detectable effect (G1-03: from --dry-run, props_design's
  predictors, which read no judged outcome; 80% power at z = 2.2414):
    C  0.0066 yards (predicted SE 0.0021, 53463 rows in 3519 games); the
       typical past effect of this kind is 0.02749: this test can see it.
    P  0.1053 yards (predicted SE 0.0342, 7038 rows in 3519 games); no
       yardstick for 'NFL passing yards MAE' (fewer than 3 past effects).
    The figures assume the null (outcomes centred on the baseline,
    2013's residuals drawn by fifth of the projection). A fail smaller
    than these is not evidence that depth says nothing.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in air_yards_test_plan.sha256 and main() refuses to
run if it moves.

  * Registered 3d42a22, 2026-12-23 (sha256 e7bc42ec9aba...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (air_yards_test.json). Both baselines
    equalled the shipped models on every row (gap 0.0).
  * NEITHER PASSES:
      C  receiving  MAE +0.0009 yards (18.827 -> 18.828; SE 0.0021, bound
                    +0.0057); 2014-19 -0.002, 2020-25 +0.003, 2026 +0.004.
                    FAIL.
      P  passing    MAE +0.026 yards (SE 0.034, bound +0.103); 2014-19
                    +0.059. FAIL.
    VERDICT: nothing ships. The receiving test could see 0.0066 yards and
    the effect is under that: depth and run-after-catch add nothing the
    model's targets and yards per target do not already carry. The data
    (player_air.csv.gz) stays for other uses.

    python nfl/engine/experiments/air_yards_test.py [--dry-run | --register]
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
import props_design as pd_  # noqa: E402

PLAN_FILE = Path(__file__).with_name("air_yards_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
Z = 2.2414
CANDIDATES = ("C", "P")
STAT = {"C": "rec", "P": "pass"}
REC_AIR = ["ew_air_share", "sw_air_share", "adot", "yac_per_rec"]
PASS_AIR = ["team_adot", "qb_adot"]
FEATURES = {"C": REC_AIR, "P": PASS_AIR}
FROM = 2009
PRIOR = (2009, 2012)
P = npr.PropsParams()
EFF_KEEP = 1 - P.eff_decay
PRIOR_N = P.eff_prior_n
POSITIONS = ("RB", "FB", "WR", "TE")
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES, "player_air": nd.PLAYER_AIR,
          "approach": nd.DATA / "approach.csv.gz", "approach_players": nd.DATA / "approach_players.csv.gz",
          "props_design": pd_.HERE}


# ---------------------------------------------------------------- the features

def air_lines(games, player_games, air):
    """Box-score lines from FROM on with air yards and yards after catch,
    in schedule order, played games only."""
    cols = ["receiving_air_yards", "receiving_yards_after_catch", "passing_air_yards"]
    a = air[["game_id", "player_id"] + cols].drop_duplicates(["game_id", "player_id"])
    pg = player_games[["game_id", "player_id", "season", "team", "position", "targets", "receptions",
                       "attempts"]]
    ln = pg.merge(a, on=["game_id", "player_id"], how="left")
    for c in cols + ["targets", "receptions", "attempts"]:
        ln[c] = pd.to_numeric(ln[c], errors="coerce").fillna(0.0).astype(float)
    played = games[games["played"].astype(bool)]
    order = {g: i for i, g in enumerate(games["game_id"])}
    ln = ln[ln["game_id"].isin(set(played["game_id"])) & (ln["season"] >= FROM)].copy()
    ln["order"] = ln["game_id"].map(order)
    return ln.sort_values(["order", "team", "player_id"], kind="mergesort").reset_index(drop=True)


def priors(ln):
    p = ln[ln["season"].between(*PRIOR)]
    out = {}
    for pos in POSITIONS + (None,):
        m = p if pos is None else p[p["position"] == pos]
        out[pos] = (float(m["receiving_air_yards"].sum() / max(m["targets"].sum(), 1.0)),
                    float(m["receiving_yards_after_catch"].sum() / max(m["receptions"].sum(), 1.0)))
    q = p[p["position"] == "QB"]
    out["pass"] = float(q["passing_air_yards"].sum() / max(q["attempts"].sum(), 1.0))
    out["team"] = float(p["passing_air_yards"].sum() / max(p["attempts"].sum(), 1.0))
    return out


class _Ew:
    __slots__ = ("v", "w", "season")

    def __init__(self):
        self.v = self.w = 0.0
        self.season = None

    def add(self, season, x, d):
        if self.season is not None and season != self.season:
            self.w *= P.offseason_keep
        self.season = season
        self.w = (1 - d) * self.w + d
        self.v += (d / self.w) * (x - self.v)


class _Air:
    __slots__ = ("ew", "sw", "air", "tgt", "yac", "rec", "pair", "att", "position")

    def __init__(self):
        self.ew, self.sw = _Ew(), _Ew()
        self.air = self.tgt = self.yac = self.rec = self.pair = self.att = 0.0
        self.position = None

    def read(self, pri):
        a, y = pri.get(self.position, pri[None])
        return [self.ew.v, self.sw.v, (self.air + PRIOR_N * a) / (self.tgt + PRIOR_N),
                (self.yac + PRIOR_N * y) / (self.rec + PRIOR_N),
                (self.pair + PRIOR_N * pri["pass"]) / (self.att + PRIOR_N)]


def states(games, player_games, air, wanted):
    """(rows, team_rows, players, teams, pri): rows {(game_id, gsis_id):
    [ew_air_share, sw_air_share, adot, yac_per_rec, qb_adot]} for every
    (game, player) of `wanted` ({game_id: [gsis ids]}) and {(game_id, team):
    team_adot}, each read before its game is folded (upcoming games too),
    and the states after the last game played."""
    ln = air_lines(games, player_games, air)
    pri = priors(ln)
    players, teams = {}, {}
    rows, team_rows = {}, {}
    by_game = {g: d for g, d in ln.groupby("game_id", sort=False)}
    for g in games.itertuples(index=False):
        for t in (g.home, g.away):
            te = teams.get(t)
            team_rows[(g.game_id, t)] = te.v if te is not None and te.w > 0 else pri["team"]
        for j in wanted.get(g.game_id, ()):
            pl = players.get(j)
            rows[(g.game_id, j)] = pl.read(pri) if pl is not None else _Air().read(pri)
        d = by_game.get(g.game_id)
        if d is None:
            continue
        tair = d.groupby("team")["receiving_air_yards"].sum().to_dict()
        tpa = d.groupby("team")[["passing_air_yards", "attempts"]].sum()
        for t, r in tpa.iterrows():
            if r["attempts"] > 0:
                teams.setdefault(t, _Ew()).add(g.season, r["passing_air_yards"] / r["attempts"], P.decay)
        for j, t, pos, tg, rc, ra, yc, pa, at in zip(d["player_id"], d["team"], d["position"], d["targets"],
                                                      d["receptions"], d["receiving_air_yards"],
                                                      d["receiving_yards_after_catch"], d["passing_air_yards"],
                                                      d["attempts"]):
            pl = players.get(j)
            if pl is None:
                pl = players[j] = _Air()
            if isinstance(pos, str):
                pl.position = pos
            ta = tair.get(t, 0.0)
            if ta > 0:
                pl.ew.add(g.season, ra / ta, P.decay)
                pl.sw.add(g.season, ra / ta, P.steady_decay)
            pl.air = EFF_KEEP * pl.air + ra
            pl.tgt = EFF_KEEP * pl.tgt + tg
            pl.yac = EFF_KEEP * pl.yac + yc
            pl.rec = EFF_KEEP * pl.rec + rc
            pl.pair = EFF_KEEP * pl.pair + pa
            pl.att = EFF_KEEP * pl.att + at
    return rows, team_rows, players, teams, pri


def wanted_rows(frame):
    out = {}
    for g, j in zip(frame["game_id"], frame["gsis_id"]):
        out.setdefault(g, []).append(j)
    return out


def add_air(frame, rows, team_rows, pri):
    """`frame` with REC_AIR and PASS_AIR, read from states()' rows (the
    priors for a row it did not read)."""
    f = frame.copy()
    none = _Air().read(pri)
    v = np.array([rows.get((g, j), none) for g, j in zip(f["game_id"], f["gsis_id"])], float).reshape(-1, 5)
    for i, c in enumerate(["ew_air_share", "sw_air_share", "adot", "yac_per_rec", "qb_adot"]):
        f[c] = v[:, i]
    f["team_adot"] = [team_rows.get((g, t), pri["team"]) for g, t in zip(f["game_id"], f["team"])]
    return f


def build():
    games, lines, frame, state = pd_.load_core()
    pf = npr.build(games, npr.load_lines(), listed=state["listed"], last=state["last_table"])
    rows, team_rows, _, _, pri = states(games, nd.load_player_games(), nd.load_player_air(), wanted_rows(pf))
    return games, add_air(pf, rows, team_rows, pri), pri


# ---------------------------------------------------------------- the run

def masks(pf, stat, pb):
    big = 60.0 if stat == "rec" else 250.0
    return {f"projected_{int(big)}_plus": (pb.to_numpy(float) >= big)}


def run(dry=False):
    t0 = time.time()
    games, pf, pri = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
           "features": FEATURES, "priors": {str(k): v for k, v in pri.items()}, "checks": {}}
    arms = {}
    for name, stat in STAT.items():
        pb, chk = pd_.yards_baseline(pf, stat)
        out["checks"][f"{stat}_baseline"] = chk
        arms[name] = (stat, pb, pd_.yards_walk(pf, stat, npr.ridge_columns(stat) + FEATURES[name]))
    if dry:
        kinds = {"rec": "NFL receiving yards MAE", "pass": "NFL passing yards MAE"}
        dr = {k: pd_.yards_dry_run(pf, s, b, c, CUT, Z, kinds[s]) for k, (s, b, c) in arms.items()}
        dr["checks"] = out["checks"]
        dr["seconds"] = round(time.time() - t0, 1)
        return dr
    for name, (stat, pb, pc) in arms.items():
        if not out["checks"][f"{stat}_baseline"]["ok"]:
            out[name] = {"scored": False, "checks": out["checks"][f"{stat}_baseline"]}
            continue
        r, sel = pd_.score_yards(pf, stat, pb, pc, CUT, Z, masks(pf, stat, pb))
        m = sel & list(masks(pf, stat, pb).values())[0]
        y = pf[npr.YARDS[stat]].to_numpy(float)
        r["big_over"] = {"rows": int(m.sum()), "base": float((y[m] > pb.to_numpy(float)[m]).mean()),
                         "candidate": float((y[m] > pc.to_numpy(float)[m]).mean())}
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
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "air_yards_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "air_yards_test")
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
