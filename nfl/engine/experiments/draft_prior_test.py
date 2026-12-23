"""A draft-capital starting point for rookies and debutants (B1-16), in the
touchdown model. Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
log loss of a model that reads these features.

  The question. A player with no NFL games reads all-zero usage
  (nfl_td._debut), so the model knows nothing of a first-round receiver
  against an undrafted one. The "no history" group is the worst-calibrated
  group in the report. Where a player was drafted is known before his
  first game. Does it help, fading as he builds a record?

  What was seen before. Nothing measured here; the report's "no history"
  calibration (said about 3%, scored about 8%) is the motivation. Nothing
  below was tuned.

  The draft record. nfl_data.load_draft() (nflverse players.csv, kept by
  sync-props-data): draft_year and draft_pick (the overall pick) by gsis
  id; rookie_season where there is no draft year. Draft facts are fixed on
  draft day, before any game they are read for. years_of_experience is
  read as of the download and is NOT used.

  The features, for a row of season S, with g his NFL games before the
  game (nfl_td's `games`) and fade = 1 / (1 + log(1 + g)):
    dp_pick   log(overall pick) x fade; undrafted, or no record: log(260)
    dp_years  min(S - entry, 10) x fade, with entry his draft year, else
              his rookie season, else S (no record)
    dp_fade   fade
  So a debut (g = 0) reads the draft in full, and by 20 games it counts a
  quarter as much.

  The candidate, a family of one (props_design.py, the vacated design),
  against the shipped model refitted (it must equal nfl_td's walk-forward
  on every row to 1e-6, or nothing is scored):
    D  touchdowns  nfl_td.FEATURES + dp_pick, dp_years, dp_fade
  (on top of what is shipped: nfl_td.FEATURES includes B1-09's last-game
  columns.)

  The rows. Every nfl_td row, seasons 2014-2026, labelled, kickoff before
  2026-12-23T00:00Z. The input files and props_design.py are hashed into
  draft_prior_test_plan.sha256 at registration and main() refuses to run if
  any has moved.

  The rule: the candidate passes only if BOTH
    (a) pooled 2014-2026: mean + z x SE(game) < 0, z = 1.9600 (one test);
    (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and 2026 alone.
  If it passes it ships into nfl_td in a separate change that reproduces
  these features on the same rows. This test changes nothing live.

  The no-history chance in the app. It stays blank unless, after the model
  ships, nfl_td.by_usage's own rule (shipped_groups(): the group's mean
  chance within 20% of its scoring rate and its log loss under the position
  base rate, in 2014-2019 and in 2020-2025, on at least 200 rows each)
  passes for "no history"; and even then it is shown only on the basis the
  bet is settled on (the chance he takes an offensive snap if active, times
  the model's chance given a snap), which needs its own measured snap
  chance first. This test reports the group's calibration with and without
  the draft columns; it does not show anything.

  Secondary, reported and never a reason to ship: each season, by
  position; the rows with g = 0, g in 1-8 and g in 9-32; the "no history"
  group's calibration in 2014-2019 and 2020-2025; each team-game's top
  three.

  Smallest detectable effect (G1-03: from --dry-run, props_design's
  predictors, which read no judged outcome; 80% power at z = 1.9600):
    D  0.00037 log loss (predicted SE 0.00013, 84728 rows in 3519
       games); the typical past effect of this kind is 0.00031:
       underpowered, a fail is not evidence of no effect.
    Only 1,577 rows of 2014-2026 are debuts (g = 0): the pooled test is
    over every row, as the approver asked, and is underpowered for an
    effect confined to new players.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in draft_prior_test_plan.sha256 and main() refuses to
run if it moves.

  * Registered e02eff3, 2026-12-23 (sha256 d3c6dc3e8573...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (draft_prior_test.json). The baseline
    equalled the shipped model on every row (gap 0.0).
  * PASS: log loss -0.000994 (0.39742 -> 0.39643; SE 0.000164, bound
    -0.000673); 2014-19 -0.00093, 2020-25 -0.00100, 2026 -0.00141; every
    season better. On players' first games (1,577 rows) -0.032.
    VERDICT: ships into nfl_td in a separate change.
  * A correction to the plan's words, found after the run: nfl_td's `games`
    column is not the count of games but log(1 + games). The registered code
    used that column as the plan says ("nfl_td's `games`"), so the fade is
    1 / (1 + log(1 + log(1 + n))) for n games: 1 at a debut, 0.59 after one
    game, 0.48 after ten, 0.40 after a hundred - not "a quarter by 20
    games". Every row carries some of the draft, which is why the pooled
    gain is spread over all seasons. The secondary slices read the same
    column: "g in 1-8" is n of 2 or more (81,652 rows, -0.00044), and "g in
    9-32" is empty. The shipped columns are the tested ones, unchanged.
  * The "no history" group with the draft columns: said 6.9% where 7.6%
    scored (2014-19, 761 rows) and 7.1% where 8.0% scored (2020-25, 716),
    log loss under the base rate in both - it meets shipped_groups()'s rule
    (without them: 3.4% and 3.0%). As the plan says, it stays blank (nfl_td
    HELD) until a snap chance gives the chance on the bet's basis.

    python nfl/engine/experiments/draft_prior_test.py [--dry-run | --register]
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

import nfl_backtest as bt  # noqa: E402
import nfl_data as nd      # noqa: E402
import nfl_td as nt        # noqa: E402
import props_design as pd_  # noqa: E402

PLAN_FILE = Path(__file__).with_name("draft_prior_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
Z = 1.9600
DRAFT = ["dp_pick", "dp_years", "dp_fade"]
UNDRAFTED = 260
MAX_YEARS = 10
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES, "draft": nd.DRAFT,
          "approach": nd.DATA / "approach.csv.gz", "approach_players": nd.DATA / "approach_players.csv.gz",
          "props_design": pd_.HERE}


def add_draft(frame, draft):
    """`frame` (nfl_td's: gsis_id, season, games) with DRAFT."""
    f = frame.copy()
    d = draft.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id")
    pick = pd.to_numeric(f["gsis_id"].map(d["draft_pick"]), errors="coerce")
    pick = pick.where(pick > 0, UNDRAFTED).fillna(UNDRAFTED).clip(upper=UNDRAFTED)
    entry = pd.to_numeric(f["gsis_id"].map(d["draft_year"]), errors="coerce")
    entry = entry.fillna(pd.to_numeric(f["gsis_id"].map(d["rookie_season"]), errors="coerce"))
    season = f["season"].astype(float)
    years = (season - entry.fillna(season)).clip(lower=0, upper=MAX_YEARS)
    fade = 1.0 / (1.0 + np.log1p(f["games"].astype(float).clip(lower=0)))
    f["dp_pick"] = np.log(pick.astype(float)) * fade
    f["dp_years"] = years * fade
    f["dp_fade"] = fade
    return f


def build():
    games, lines, frame, state = pd_.load_core()
    return games, add_draft(frame, nd.load_draft())


def masks(frame):
    g = frame["games"].to_numpy(float)
    return {"debut": g == 0, "games_1_8": (g >= 1) & (g <= 8), "games_9_32": (g >= 9) & (g <= 32)}


def no_history(frame, pb, pc):
    """The "no history" group's calibration, as nfl_td.by_usage reads it."""
    groups = nt.frame_groups(frame)
    base = nt.walk_forward(frame, kinds=("base",))["base"]
    out = {}
    for lo, hi in (nt.DEV, nt.CONFIRM):
        m = (nt.labelled(frame) & frame["season"].between(lo, hi) & (groups == nt.NO_HISTORY)
             & pb.notna() & pc.notna() & base.notna())
        y = frame.loc[m, "scored"].to_numpy(float)
        r = {"rows": int(m.sum()), "observed": float(y.mean()) if m.any() else None}
        for name, p in (("shipped", pb), ("draft", pc)):
            pp = p[m].to_numpy(float)
            r[name] = {"predicted": float(pp.mean()) if m.any() else None,
                       "ratio": float(pp.mean() / y.mean()) if m.any() and y.mean() > 0 else None,
                       "log_loss": bt.log_loss(pp, y) if m.any() else None}
        r["base_log_loss"] = bt.log_loss(base[m].to_numpy(float), y) if m.any() else None
        out[f"{lo}-{hi}"] = r
    for name in ("shipped", "draft"):
        out[f"{name}_would_show"] = nt._ships([
            {"rows": v["rows"], "ratio": v[name]["ratio"], "log_loss": v[name]["log_loss"],
             "base_log_loss": v["base_log_loss"]} for k, v in out.items() if isinstance(v, dict) and "rows" in v])
    return out


def run(dry=False):
    t0 = time.time()
    games, f = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT), "z": Z,
           "features": DRAFT, "checks": {}}
    pb, chk = pd_.td_baseline(f)
    out["checks"]["td_baseline"] = chk
    pc = pd_.td_walk(f, list(nt.FEATURES) + DRAFT)
    if dry:
        dr = {"D": pd_.td_dry_run(f, pb, pc, CUT, Z), "checks": out["checks"],
              "debut_rows": int(((f["games"] == 0) & (f["season"] >= 2014)).sum()),
              "seconds": round(time.time() - t0, 1)}
        return dr
    if chk["ok"]:
        r, _ = pd_.score_td(f, pb, pc, CUT, Z, masks(f))
        r["scored"] = True
        r["no_history"] = no_history(f, pb, pc)
        out["D"] = r
    else:
        out["D"] = {"scored": False, "checks": chk}
    out["verdict"] = {"ship": ["D"] if out["D"].get("scored") and out["D"]["rule"]["pass"] else [],
                      "not_scored": [] if out["D"].get("scored") else ["D"]}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power estimate only; reads no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "draft_prior_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "draft_prior_test")
    result = run()
    result.update(plan_sha256=stored["sha256"], plan_registered_at=stored["registered_at"],
                  inputs=stored["inputs"], plan=pd_.plan_text(__doc__))
    pd_.write_once(OUT, result)
    print(pd_.summary_line("D", result["D"]))
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
