"""The players likeliest to score - "if he plays". One pre-registered test
of a player's share of his club's expected goals against two yardsticks,
run once.

PRE-REGISTERED PLAN - written 2026-12-23, before any scorer forecast of a
judged match was scored.

  The question. For a club's match, the card would list the players
  likeliest to score: each one's chance to score at least once if he takes
  the field. Is a player's recent share of his club's goals, times the
  club's expected goals on the card, times his usual minutes, better than
  his raw scoring rate - and better than giving every player of his
  position the same share?

  The forecast, fixed now and never tuned (soccer_goals, its notes; the
  constants WINDOW 38, RECENT 3, LAST_APPS 10, SHRINK 5, MIN_HISTORY 5):
  from the club's last 38 league matches with line-ups on file, on days
  before the match - a candidate is a player who took the field in one of
  the club's last 3; his share is (his goals + 5 s_pos) / (the club's goals
  while he was on + 5), his minutes the mean of his last 10 appearances
  over 90, the club's rate lam_club the card's expected goals for it (the
  shown matrix's lam for the home side, nu for the away: soccer_scores.walk
  - the market-implied matrix where priced, the model's own elsewhere), and
    share     1 - exp(-share * lam_club * minutes)    (the candidate)
    raw       (appearances with a goal + 0.5) / (appearances + 1)
    position  1 - exp(-s_pos * lam_club * minutes)
  s_pos, each position group's (G D M F, and U: all) goals over the club's
  goals while its players were on, is fitted once on the warm-up seasons
  (ESPN's 2019 and 2020, the five leagues; soccer_goals.position_shares)
  and written into soccer_goals.POSITION_SHARE and this registration.

  The data. ESPN's match summaries (espn_goals.py, soccer/data/espn_goals/):
  the scoring plays (own goals never count for the player) and the
  line-ups (starter, the minutes he came on and went off; a red card ends
  his match). football-data.co.uk's prices and the model as the predict run
  reads them (goals_data.matrices), joined by goals_data.join.

  The rows. One per candidate who took the field in the match (the "if he
  plays" the number claims; a candidate who did not play is not a row), for
  every final of the top five (E0 SP1 I1 D1 F1) in ESPN's seasons 2021 to
  2025 (2021-22 to 2025-26) whose scoring plays add up to the score and
  that has line-ups, that joins a football-data.co.uk result with a shown
  matrix, and whose club has at least 5 earlier matches on file. The
  outcome: he scored at least one goal (own goals apart).

  The measure. Per row the log loss of each forecast; d = share's less
  raw's, and share's less position's. Mean d, its standard error clustered
  by ISO week of the match, and a 95% interval from a cluster bootstrap
  over the weeks (2,000 resamples, seed 20261223; goals_data.bootstrap).

  The rule. PASS when there are at least 10,000 rows AND the bootstrap
  interval's upper end is below 0 for BOTH differences. Anything else
  fails: nothing ships but the record, in the README. Reported beside it,
  deciding nothing: Brier scores of the three; n and both mean d per
  league and per season; the calibration of share in bins of its chance
  (0-0.05, 0.05-0.1, 0.1-0.15, 0.15-0.2, 0.2-0.3, 0.3-0.4, 0.4-0.5, 0.5-1:
  rows, mean predicted, observed) and in the large; for the three
  candidates of each club with the highest share chance - the card's list
  - how many took the field (the "if he plays" left out of the number) and,
  of those, how many scored against the chances given.

  One look. main() refuses to run if the result file exists, and checks
  the plan's hash and the input files' hashes against the registration.
  --dry-run reads no goal of a judged match.

  If it passes, the opened card of a top-five match lists each club's
  three likeliest scorers with their chance "if he plays" and this test's
  numbers beside it; no other league lists any (no line-ups collected or
  measured for them). Whether a player will play is not measured and is
  never claimed.

  Smallest detectable effect: about 0.0051 nats a row for share against
  raw, 0.0012 for share against position (two-sided 95%, 80% power:
  scripts/power_check.mde of the standard error predicted from the
  forecasts alone, clustered by ISO week, on --dry-run's stand-in - ESPN
  2020's 49,533 rows with s_pos from 2019 alone, 0.0040 and 0.00098 -
  scaled to the about 241,000 rows the judged seasons' 8,902 finals give
  at 2020's 27 a match). No earlier test of a scorer forecast exists here,
  so there is no yardstick of the effect to expect.

POST-REGISTRATION NOTES - below this line; the hashed plan ends above.

  2026-12-24, after the one run (scorers_test.json, registered
  2026-12-24T01:03Z, run once at 01:05Z). FAIL. On 251,530 player-matches
  (187 weeks; 96,476 more candidates did not take the field), the share
  forecast beat the raw rate - log loss 0.2599 against 0.2722, mean d
  -0.0123 (bootstrap 95% -0.0138 to -0.0108) - but lost to an equal share
  by position, 0.2584: mean d +0.0015 (+0.0007 to +0.0022), worse in every
  league and every season. Its calibration is too spread: the players it
  gives under 5% scored 3.4% of the time (it said 1.8%), those it gives
  30-40% scored 29.4% (said 34.1%); the three it would list per club took
  the field 83% of the time and, of those, 21.0% scored against 23.4%
  said. Nothing ships: no card lists any scorer; the README records the
  failure with these numbers. A player's own share, shrunk by 5 club goals,
  carries more noise than signal here; a stronger shrink or a shot-based
  share would be a new plan and a new test, never a re-run of this one.
"""

import argparse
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
sys.path.insert(0, str(ENGINE.parents[1] / "scripts"))

import espn_goals as eg                  # noqa: E402
import soccer_data as sd                 # noqa: E402
import soccer_goals as sg                # noqa: E402
from experiments import goals_data as gd  # noqa: E402

PLAN_START = "PRE-REGISTERED PLAN"
PLAN_END = "POST-REGISTRATION NOTES"
PLAN_FILE = Path(__file__).with_name("scorers_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")

LEAGUES = ("E0", "SP1", "I1", "D1", "F1")
WARM = (2019, 2020)
SEASONS = (2021, 2022, 2023, 2024, 2025)
MIN_ROWS = 10000
ARMS = ("share", "raw", "position")
BINS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 1.0)


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_files():
    files = []
    for code in LEAGUES:
        slug = eg.slug_of(code)
        for y in WARM + SEASONS:
            for p in (eg.season_path(slug, y), eg.season_path(slug, y, players=True)):
                if p.exists():
                    files.append(p)
    return files


def file_hashes():
    root = ENGINE.parents[1]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files()}


def warm_shares():
    """s_pos on the warm-up seasons alone (no judged match read)."""
    ms, ps = eg.load(LEAGUES, WARM)
    return sg.position_shares(sg.club_matches(ms, ps, eg.decode_goals))


def check_plan(path=PLAN_FILE, register=False):
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        if stored.get("inputs") and stored["inputs"] != file_hashes():
            raise SystemExit("the input files differ from the registered ones")
        if stored.get("position_share") != sg.POSITION_SHARE:
            raise SystemExit("soccer_goals.POSITION_SHARE is not the registered one")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    if "SDE_PLACEHOLDER" in plan_text():
        raise SystemExit("the plan must state its smallest detectable effect (--dry-run) before registering")
    shares = warm_shares()
    if sg.POSITION_SHARE != shares:
        raise SystemExit(f"set soccer_goals.POSITION_SHARE to the warm-up shares first: {json.dumps(shares)}")
    stored = {"sha256": current, "inputs": file_hashes(), "position_share": shares,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of scorers_test plan_text(), every input file and the warm-up position shares, "
                      "written before any scorer forecast of a judged match was scored; main() refuses to run "
                      "if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the rows

def build(seasons=SEASONS, shares=None, log=print, history=WARM + SEASONS):
    """Every row of `seasons`: league, season, day, event, club, athlete,
    pos, the three forecasts and y (scored). history: the ESPN seasons the
    clubs' histories are read from."""
    ms, ps = eg.load(LEAGUES, history)
    clubs = sg.club_matches(ms, ps, eg.decode_goals)
    espn, _ = gd.espn_frame(LEAGUES, seasons)
    frame = sd.load_matches(leagues="all")
    joined, report = gd.join(espn, frame, LEAGUES)
    idx, mats, info, own, preds = gd.matrices(frame, log)
    pos = {i: k for k, i in enumerate(idx)}
    lam = info["lam"].to_numpy(float)
    nu = info["nu"].to_numpy(float)
    src = info["source"].to_numpy()
    out = []
    for r in joined.itertuples():
        if r.fd not in pos or not isinstance(src[pos[r.fd]], str):
            continue
        k = pos[r.fd]
        for side, rate in (("home_id", lam[k]), ("away_id", nu[k])):
            club = str(getattr(r, side))
            lst = clubs.get((r.league, club)) or []
            me = next((x for x in lst if x["event_id"] == str(r.event_id)), None)
            if me is None:
                continue
            hist = sg.history_before(lst, r.day)
            if len(hist) < sg.MIN_HISTORY or not np.isfinite(rate):
                continue
            cands = sg.candidates(hist)
            ranked = sorted(cands, key=lambda a: (-sg.chances(cands[a], rate, shares)["share"], a))
            top = set(ranked[:sg.TOP])
            for aid, c in cands.items():
                played = aid in me["apps"]
                ch = sg.chances(c, rate, shares)
                out.append({"league": r.league, "season": int(r.season), "day": r.day, "event": str(r.event_id),
                            "club": club, "athlete": aid, "pos": c["pos"], "played": played, "top": aid in top,
                            "y": (me["apps"][aid][2] > 0) if played else None, "source": src[k], **ch})
    return pd.DataFrame(out), report


def _bin_loss(p, y):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def judge(rows, report):
    played = rows[rows["played"]].copy()
    y = played["y"].astype(float).to_numpy()
    w = gd.week(played["day"])
    ll = {a: _bin_loss(played[a], y) for a in ARMS}
    diffs = {}
    for a in ("raw", "position"):
        diffs[f"share_minus_{a}"] = gd.bootstrap(ll["share"] - ll[a], w)
    passed = bool(len(played) >= MIN_ROWS and all(d["hi"] is not None and d["hi"] < 0 for d in diffs.values()))
    p = played["share"].to_numpy(float)
    b = np.clip(np.digitize(p, BINS[1:-1]), 0, len(BINS) - 2)
    cal = [{"lo": BINS[i], "hi": BINS[i + 1], "rows": int((b == i).sum()),
            "mean_p": float(p[b == i].mean()) if (b == i).any() else None,
            "observed": float(y[b == i].mean()) if (b == i).any() else None} for i in range(len(BINS) - 1)]
    top = rows[rows["top"]]
    tp = top[top["played"]]
    listed = {"listed": int(len(top)), "took_the_field": int(len(tp)),
              "share_played": float(len(tp) / len(top)) if len(top) else None,
              "scored": int(tp["y"].astype(bool).sum()), "mean_p": float(tp["share"].mean()) if len(tp) else None,
              "observed": float(tp["y"].astype(float).mean()) if len(tp) else None}
    per = {}
    for key, col, vals in (("by_league", "league", LEAGUES), ("by_season", "season", SEASONS)):
        per[key] = {str(v): {"n": int(s.sum()), "share_minus_raw": float((ll["share"] - ll["raw"])[s].mean()),
                             "share_minus_position": float((ll["share"] - ll["position"])[s].mean())}
                    for v in vals for s in [(played[col] == v).to_numpy()] if s.any()}
    registry = [{"arm": k.replace("_", " "), "kind": "soccer anytime scorer log loss", "n": v["n"], "effect": v["mean"],
                 "lo": v["lo"], "hi": v["hi"], "alpha": 0.05, "se": v["se"], "better": "lower"}
                for k, v in diffs.items()]
    return {"verdict": "PASS" if passed else ("FAIL (too few rows)" if len(played) < MIN_ROWS else "FAIL"),
            "rule": f"n >= {MIN_ROWS} and the bootstrap 95% upper end of both mean d < 0",
            "rows": int(len(played)), "candidates_not_played": int((~rows["played"]).sum()),
            "scored_rate": float(y.mean()), "log_loss": {a: float(v.mean()) for a, v in ll.items()},
            "brier": {a: float(((played[a].to_numpy(float) - y) ** 2).mean()) for a in ARMS},
            "differences": diffs, "calibration": {"bins": cal, "in_the_large": {"mean_p": float(p.mean()),
                                                                                 "observed": float(y.mean())}},
            "listed_top3": listed, **per, "join": report, "position_share": sg.POSITION_SHARE,
            "registry": registry}


# ---------------------------------------------------------------- the dry run

def dry_run(log=print):
    """The predicted standard error of both differences from forecasts
    alone (power_check.predicted_se, clustered by week), on a stand-in: the
    warm-up's second season (ESPN 2020) with shares from 2019 alone - no
    judged match read. Scaled to the rows the judged seasons would have."""
    import power_check
    ms, ps = eg.load(LEAGUES, (2019,))
    shares = sg.position_shares(sg.club_matches(ms, ps, eg.decode_goals))
    rows, report = build(seasons=(2020,), shares=shares, log=log, history=WARM)
    played = rows[rows["played"]]
    w = gd.week(played["day"])
    out = {"stand_in": "ESPN 2020 rows, s_pos from 2019", "rows": int(len(played)), "join": report,
           "position_share_2019": shares}
    for a in ("raw", "position"):
        p0, p1 = played[a].to_numpy(float), played["share"].to_numpy(float)
        se = power_check.predicted_se(list(p0), list(p1), list((p0 + p1) / 2), list(w))
        out[f"share_vs_{a}"] = {"predicted_se": se, "smallest_detectable_effect": power_check.mde(se, 0.05)}
        for planned in (40000, 80000):
            s = se * (len(played) / planned) ** 0.5
            out[f"share_vs_{a}"][f"at_{planned}"] = {"se": s, "smallest_detectable_effect": power_check.mde(s, 0.05)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the predicted SE on a stand-in; no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan, the inputs and the shares (once)")
    ap.add_argument("--shares", action="store_true", help="print the warm-up position shares")
    a = ap.parse_args(argv)
    if a.shares:
        print(json.dumps(warm_shares()))
        return
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1, default=float))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    t0 = time.time()
    rows, report = build()
    result = dict(judge(rows, report), generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"], json.dumps(result["differences"], default=float))


if __name__ == "__main__":
    main()
