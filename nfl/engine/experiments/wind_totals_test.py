"""Wind and game totals: does betting the under in windy games beat the
closing total? One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-20, before this file computed any
win rate of any wind rule.

  What was seen before. nfl/VARIABLES.md (measured 2026-12-20) reports that
  recorded wind correlates -0.078 (2006-2015) and -0.084 (2016-2025) with
  (final total - closing total) on outdoor games. So the DIRECTION is known
  in both periods; what has not been measured is whether any betting rule
  built on it wins often enough to pay -110. This test measures that.

  UPPER BOUND, NOT A LIVE RULE. The wind is the schedule's recorded game
  condition (nflverse games.csv, from the game's own report), not a forecast
  that existed before kickoff. A forecast is noisier, so a live rule can do
  no better than this. A pass therefore ships nothing: it only earns
  storing wind forecasts before each kickoff, and a test on those.

  The rows. nfl/data/games.csv.gz: games played, with both scores and a
  closing total (total_line), roof "outdoors" or "open", and a recorded
  wind. Rows with no recorded wind are not bet (recorded on about 3 in 4
  outdoor games through 2019 and about half since 2020; reported).
  DEV 2006-2015, CONFIRM 2016-2025; 2026 (games before 2026-12-20) is
  reported and never decides.

  The bet. The under at the closing total when wind >= W mph. It wins when
  the final total is below the line, loses above it; a push is no bet.

  The choice, on DEV only. W from {10, 12, 15, 18, 20}: the highest DEV
  under win rate among those with at least 100 DEV bets; a tie goes to the
  lower W.

  The rule, on CONFIRM. The chosen W passes only if its 2016-2025 under win
  rate has a one-sided 95% Wilson lower bound (z = 1.645) above 0.5238, the
  win rate -110 needs to break even.

  Secondary, reported and never a reason to pass: every W's win rate in
  both periods and 2026; the return at the schedule's own closing under
  price where it has one (else none); the season-by-season win rate of the
  chosen W; and, beside wind, cold (temp <= 25F) as a second under rule.

  One run; the result file is never overwritten. The input file is hashed
  at registration and main() refuses to run if it has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in wind_totals_test_plan.sha256 and main() refuses
to run if it moves.

  Run once, 2026-12-20 (plan sha256 re-checked: 9fac8aa71917). Result in
  wind_totals_test.json.

  VERDICT: FAIL. DEV chose W = 18 (73 of 119, 61.3%). On CONFIRM it won 40
  of 73 (54.8%); the Wilson lower bound 0.452 is below 0.5238. Nothing ships
  and no forecasts are stored on this test's account.

  Reported, never a pass: the lower thresholds held up better on CONFIRM
  (W = 10: 348 of 603, 57.7%, lower bound 0.544; W = 12: 237 of 408, 58.1%,
  lower bound 0.540; return at the closing under price +11.9% and +12.4%).
  They were not the registered rule, and choosing them now would be choosing
  after the result. The wind's direction was also seen in this period before
  the plan (r -0.084), so this is not a blind confirmation. And it is the
  recorded game wind, not a forecast: an upper bound. At most it is a
  hypothesis for a new test on forecasts stored before kickoff.

  Cold (temp <= 25F) changed sides: the under won 22 of 66 on DEV (33%) and
  36 of 62 on CONFIRM (58%). No rule.

  A correction to the plan's description (it changes no rule; the rows are
  as defined): wind is recorded on 93-100% of outdoor games with a closing
  total in most seasons, not "3 in 4" and "about half". The gaps are 2022
  (54%), 2023 (79%) and 2026 so far (30%, 12 bets at W = 10). The earlier
  figure was taken over a different set of games.

    python nfl/engine/experiments/wind_totals_test.py
"""

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import nfl_data as nd  # noqa: E402

PLAN_FILE = Path(__file__).with_name("wind_totals_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
DEV, CONFIRM, LATEST = (2006, 2015), (2016, 2025), 2026
CUT = pd.Timestamp("2026-12-20")
THRESHOLDS = (10, 12, 15, 18, 20)
MIN_DEV_BETS = 100
BREAK_EVEN = 110 / 210            # 0.5238
Z = 1.645
COLD_F = 25
OUTDOOR = ("outdoors", "open")


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_sha256(path=nd.GAMES):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_plan(path=PLAN_FILE):
    current, inp = plan_sha256(), input_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}")
        if stored["games_sha256"] != inp:
            raise SystemExit("nfl/data/games.csv.gz has moved since registration")
        return stored
    stored = {"sha256": current, "games_sha256": inp,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of wind_totals_test plan_text() and of nfl/data/games.csv.gz, "
                      "written before the run; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def wilson_lower(wins, n, z=Z):
    if n == 0:
        return None
    p = wins / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / (1 + z * z / n)


def _payout(american):
    return american / 100 if american > 0 else 100 / -american


def rows(games):
    g = games.copy()
    g["gameday"] = pd.to_datetime(g["gameday"], errors="coerce")
    g = g[g["home_score"].notna() & g["away_score"].notna() & g["total_line"].notna()
          & g["roof"].isin(OUTDOOR) & (g["gameday"] < CUT)]
    g["points"] = g["home_score"] + g["away_score"]
    g = g[g["points"] != g["total_line"]].copy()          # a push is no bet
    g["under"] = (g["points"] < g["total_line"]).astype(int)
    return g


def tally(g):
    n, wins = int(len(g)), int(g["under"].sum())
    priced = g[g["under_odds"].notna()]
    ret = None
    if len(priced):
        pay = priced["under_odds"].astype(float).map(_payout)
        ret = float(np.where(priced["under"] == 1, pay, -1.0).mean())
    return {"bets": n, "wins": wins, "rate": wins / n if n else None,
            "wilson_lower": wilson_lower(wins, n), "priced": int(len(priced)), "return_at_close": ret}


def period(g, span):
    return g[g["season"].between(*span)]


def choose(g):
    dev = period(g, DEV)
    table = {w: tally(dev[dev["wind"] >= w]) for w in THRESHOLDS}
    ok = [w for w in THRESHOLDS if table[w]["bets"] >= MIN_DEV_BETS]
    if not ok:
        return None, table
    best = max(ok, key=lambda w: (table[w]["rate"], -w))
    return best, table


def run(games=None):
    raw = pd.read_csv(nd.GAMES, low_memory=False) if games is None else games
    g = rows(raw)
    outdoor = g.copy()
    windy = g[g["wind"].notna()]
    coverage = {str(s): float(d["wind"].notna().mean()) for s, d in outdoor.groupby("season")}
    w, dev_table = choose(windy)
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "outdoor_bets_possible": int(len(outdoor)), "with_wind": int(len(windy)),
           "wind_coverage_by_season": coverage, "chosen_w": w,
           "every_w": {str(t): {"dev": dev_table[t], "confirm": tally(period(windy, CONFIRM)[period(windy, CONFIRM)["wind"] >= t]),
                                "2026": tally(windy[(windy["season"] == LATEST) & (windy["wind"] >= t)])}
                       for t in THRESHOLDS}}
    if w is None:
        out["verdict"] = {"pass": False, "reason": "no W had 100 DEV bets"}
        return out
    conf = period(windy, CONFIRM)
    chosen = tally(conf[conf["wind"] >= w])
    passed = chosen["wilson_lower"] is not None and chosen["wilson_lower"] > BREAK_EVEN
    sel = windy[windy["wind"] >= w]
    out["confirm"] = chosen
    out["by_season"] = {str(s): tally(d) for s, d in sel.groupby("season")}
    cold = g[g["temp"].notna() & (g["temp"] <= COLD_F)]
    out["cold"] = {"dev": tally(period(cold, DEV)), "confirm": tally(period(cold, CONFIRM)),
                   "2026": tally(cold[cold["season"] == LATEST])}
    out["verdict"] = {"pass": bool(passed), "w": w, "break_even": BREAK_EVEN,
                      "next": ("store wind forecasts before kickoff and test a forecast rule" if passed
                               else "nothing")}
    return out


def main(argv=None):
    if OUT.exists():
        print(f"{OUT.name} already holds the registered run's result; nothing run.")
        return 1
    registered = check_plan()
    print(f"plan sha256 {registered['sha256'][:12]} registered {registered['registered_at']}")
    result = run(pd.read_csv(nd.GAMES, low_memory=False))
    result.update(plan_sha256=registered["sha256"], plan_registered_at=registered["registered_at"],
                  games_sha256=registered["games_sha256"], plan=plan_text())
    if OUT.exists():
        raise SystemExit(f"{OUT.name} appeared during the run; not overwritten")
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"  chosen W {result['chosen_w']}; DEV {result['every_w'][str(result['chosen_w'])]['dev'] if result['chosen_w'] else None}")
    print(f"  CONFIRM {result.get('confirm')}")
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
