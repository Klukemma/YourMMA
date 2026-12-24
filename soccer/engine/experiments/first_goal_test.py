"""Which side scores first - or nobody? One pre-registered test of the
card's score matrix against a constant, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before any first-goal forecast was
scored against a first goal.

  The question. The card shows one score matrix per match. Read as two
  independent scoring rates (soccer_goals.first_goal), it gives the chance
  that the home side scores first, that the away side does, and that there
  is no goal. Is that better than a constant?

  The arms, fixed now and never tuned (soccer_goals.first_goal on a matrix
  and the two rates behind it: P(no goal) is the matrix's 0-0, the rest is
  split lam / (lam + nu)):
    K  the market-implied matrix - soccer_scores.walk's, where the
       home/draw/away and the over/under 2.5 are priced: what a priced card
       shows;
    M  the model's own matrix (shots_ratings' lam, nu, rho): what a card
       with no price shows;
    C  the constant: each league's home-first, away-first and no-goal
       frequencies over its earlier ESPN seasons on file (every match whose
       scoring plays add up to its score, dated before the season's first
       match), half a match added to each.

  The data. ESPN's match summaries (espn_goals.py, soccer/data/espn_goals/,
  fetched by the sync-goals mode): the first scoring play of each final,
  the shoot-out left out, an own goal counting for the side it counts for.
  football-data.co.uk's results, prices and the model as the predict run
  reads them (soccer_data.load_matches(leagues="all"), goals_data.matrices).

  The rows. The top five (E0 SP1 I1 D1 F1), ESPN's seasons 2020 to 2025
  (2020-21 to 2025-26; 2019-20 is the warm-up C learns from; 2026-27 is
  live and never judged): every ESPN final whose scoring plays add up to
  the final score (goals_ok), that joins a football-data.co.uk result
  (goals_data.join: both clubs mapped, the same day or one either side, the
  same score), and for which K, M and C all exist.

  The measure. Three outcomes: home first, away first, no goal. Per match
  d = log loss of the arm less C's, for K and for M. Mean d over the rows,
  its standard error clustered by ISO week, and a 95% interval from a
  cluster bootstrap over the weeks (2,000 resamples, seed 20261223;
  goals_data.bootstrap).

  The rule. K PASSES when there are at least 3,000 rows AND the bootstrap
  interval's upper end of K's mean d is below 0. M likewise, judged on its
  own. A passing arm ships on the cards whose matrix it is: K's on a card
  whose matrix is the market's, M's on a card whose matrix is the model's.
  An arm that fails ships nothing, and the README says so with its numbers.
  Reported beside it, deciding nothing: K less M the same way; n and mean d
  per league and per season; the calibration of K and of M per outcome in
  ten bins of predicted chance, 0-0.1 to 0.9-1 (rows, mean predicted,
  observed frequency), and in the large (mean predicted against observed);
  each league's join (ESPN finals, joined, unmapped, no match, score
  differs) and its share of finals whose plays did not add up.

  One look. main() refuses to run if the result file exists, and checks
  the plan's hash and the input files' hashes against the registration.
  --dry-run reads no first goal of a judged match.

  If it passes, the card of a top-five match shows "First goal" - home,
  away, no goal - from the matrix it already shows, with this test's
  numbers beside it; no other league shows one (no goal times collected or
  measured for them).

  Smallest detectable effect: 0.0092 nats a match for K against C, 0.0083
  for M against C (two-sided 95%, 80% power: scripts/power_check.mde of
  the standard error predicted from the forecasts alone, 0.0033 and 0.0030,
  on the 10,726 rows --dry-run found, clustered by ISO week, C there the
  warm-up season's frequencies; K less M: 0.0026). No earlier test of a
  first-goal forecast exists here, so there is no yardstick of the effect
  to expect; K and M move the three chances by 0.087 and 0.080 on average
  from C's.

POST-REGISTRATION NOTES - below this line; the hashed plan ends above.

  2026-12-24, after the one run (first_goal_test.json, registered
  2026-12-24T01:03Z, run once at 01:05Z). Both arms PASS: on 10,722 rows
  (223 weeks; every ESPN final of the six seasons joined but one Serie A
  match), K's log loss 0.834 against C's 0.885, mean d -0.051 (bootstrap
  95% -0.057 to -0.046); M's 0.838, mean d -0.047 (-0.052 to -0.041). K
  beat M by 0.0045 (-0.0063 to -0.0028). Every league and every season
  went the same way (K less C from -0.043 to -0.060 a season). In the
  large K said home first 51.4% (happened 50.7%), away first 41.4%
  (42.9%), no goal 7.1% (6.4%): no goal is a little too high and the away
  side's first goal a little too low, in both arms - kept as a caveat in
  the README, not corrected (a correction would need its own test). So the
  card of an open top-five match shows the first goal from the matrix it
  already shows, K's numbers beside a priced card, M's beside the rest.
"""

import argparse
import hashlib
import json
import math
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
PLAN_FILE = Path(__file__).with_name("first_goal_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")

LEAGUES = ("E0", "SP1", "I1", "D1", "F1")
WARM = (2019,)
SEASONS = (2020, 2021, 2022, 2023, 2024, 2025)
MIN_ROWS = 3000
BINS = np.round(np.arange(0, 1.01, 0.1), 2)


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_files():
    """Every stored ESPN file the test reads (football-data.co.uk's files
    are rewritten by the runs and are not hashed)."""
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


def check_plan(path=PLAN_FILE, register=False):
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        if stored.get("inputs") and stored["inputs"] != file_hashes():
            raise SystemExit("the input files differ from the registered ones")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    if "SDE_PLACEHOLDER" in plan_text():
        raise SystemExit("the plan must state its smallest detectable effect (--dry-run) before registering")
    stored = {"sha256": current, "inputs": file_hashes(),
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of first_goal_test plan_text() and of every input file, written before any "
                      "first-goal forecast of a judged match was scored; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the rows

def constant(espn, seasons):
    """C per ESPN match row: each league's earlier seasons' frequencies
    (home, away, none), half a match each; NaN where none earlier."""
    out = np.full((len(espn), 3), np.nan)
    ok = espn["first"].notna().to_numpy()
    first = espn["first"].to_numpy()
    days = espn["day"].to_numpy()
    for code in espn["league"].unique():
        lg = (espn["league"] == code).to_numpy()
        for s in seasons:
            rows = lg & (espn["season"] == s).to_numpy()
            if not rows.any():
                continue
            train = lg & ok & (days < days[rows].min())
            if not train.any():
                continue
            cnt = np.array([(first[train] == o).sum() for o in sg.OUTCOMES], float) + 0.5
            out[rows] = cnt / cnt.sum()
    return out


def build(log=print):
    """Every candidate row (judged seasons and warm-up) with the three arms'
    forecasts; the outcome column is "first"."""
    espn, _ = gd.espn_frame(LEAGUES, WARM + SEASONS)
    fc = constant(espn, WARM + SEASONS)
    for j, o in enumerate(sg.OUTCOMES):
        espn[f"C_{o}"] = fc[:, j]
    frame = sd.load_matches(leagues="all")
    joined, report = gd.join(espn, frame, LEAGUES)
    idx, mats, info, own, preds = gd.matrices(frame, log)
    pos = {i: k for k, i in enumerate(idx)}
    joined = joined[joined["fd"].isin(pos)].copy()
    k = np.array([pos[i] for i in joined["fd"]], dtype=int)
    market = (info["source"].to_numpy() == "market")[k]
    fk = sg.first_goal(mats[k], info["lam"].to_numpy(float)[k], info["nu"].to_numpy(float)[k])
    fk[~market] = np.nan
    fm = sg.first_goal(own, preds.loc[idx, "lam"].to_numpy(float), preds.loc[idx, "nu"].to_numpy(float))[k]
    for name, f in (("K", fk), ("M", fm)):
        for j, o in enumerate(sg.OUTCOMES):
            joined[f"{name}_{o}"] = f[:, j]
    return joined, report


def judged(rows):
    keep = rows["season"].isin(SEASONS) & rows["first"].notna()
    for name in ("K", "M", "C"):
        keep &= rows[[f"{name}_{o}" for o in sg.OUTCOMES]].notna().all(axis=1)
    return rows[keep]


def loss(rows, name):
    y = rows["first"].map(sg.outcome_index).to_numpy()
    p = rows[[f"{name}_{o}" for o in sg.OUTCOMES]].to_numpy(float)
    return -np.log(np.clip(p[np.arange(len(p)), y], 1e-12, 1))


def calibration(rows, name):
    out = {}
    for o in sg.OUTCOMES:
        p = rows[f"{name}_{o}"].to_numpy(float)
        y = (rows["first"] == o).to_numpy(float)
        b = np.clip(np.digitize(p, BINS[1:-1]), 0, len(BINS) - 2)
        out[o] = {"in_the_large": {"mean_p": float(p.mean()), "observed": float(y.mean())},
                  "bins": [{"lo": float(BINS[i]), "hi": float(BINS[i + 1]), "rows": int((b == i).sum()),
                            "mean_p": float(p[b == i].mean()) if (b == i).any() else None,
                            "observed": float(y[b == i].mean()) if (b == i).any() else None}
                           for i in range(len(BINS) - 1)]}
    return out


def judge(rows, report, espn_counts):
    w = gd.week(rows["day"])
    lc, lk, lm = loss(rows, "C"), loss(rows, "K"), loss(rows, "M")
    arms = {}
    for name, l in (("K", lk), ("M", lm)):
        b = gd.bootstrap(l - lc, w)
        b["passed"] = bool(b["n"] >= MIN_ROWS and b["hi"] is not None and b["hi"] < 0)
        b["log_loss"], b["log_loss_constant"] = float(l.mean()), float(lc.mean())
        arms[name] = b
    per_league = {lg: {"n": int(s.sum()), "K_minus_C": float((lk - lc)[s].mean()), "M_minus_C": float((lm - lc)[s].mean()),
                       "K_minus_M": float((lk - lm)[s].mean())}
                  for lg in LEAGUES for s in [(rows["league"] == lg).to_numpy()] if s.any()}
    per_season = {int(y): {"n": int(s.sum()), "K_minus_C": float((lk - lc)[s].mean()),
                           "M_minus_C": float((lm - lc)[s].mean())}
                  for y in SEASONS for s in [(rows["season"] == y).to_numpy()] if s.any()}
    verdict = {k: ("PASS" if v["passed"] else "FAIL") for k, v in arms.items()}
    registry = [{"arm": f"{k} minus constant", "kind": "soccer first goal log loss", "n": v["n"], "effect": v["mean"],
                 "lo": v["lo"], "hi": v["hi"], "alpha": 0.05, "se": v["se"], "better": "lower"}
                for k, v in arms.items()]
    return {"verdict": verdict, "rule": f"n >= {MIN_ROWS} and the bootstrap 95% upper end of mean d < 0, per arm",
            "arms": arms, "K_minus_M": gd.bootstrap(lk - lm, w),
            "outcomes": {o: float((rows["first"] == o).mean()) for o in sg.OUTCOMES},
            "by_league": per_league, "by_season": per_season,
            "calibration": {"K": calibration(rows, "K"), "M": calibration(rows, "M")},
            "join": report, "espn": espn_counts, "registry": registry}


def espn_counts():
    out = {}
    for code in LEAGUES:
        slug = eg.slug_of(code)
        for y in WARM + SEASONS:
            ms = eg.read_matches(slug, y)
            out[f"{code} {y}"] = {"finals": len(ms), "summaries": sum(1 for m in ms if m.get("summary_at")),
                                  "goals_ok": sum(1 for m in ms if str(m.get("goals_ok")) == "True")}
    return out


# ---------------------------------------------------------------- the dry run

def dry_run(log=print):
    """The predicted standard error of K's and M's mean d, from forecasts
    alone (power_check's formula, three outcomes, clustered by week): C is
    the warm-up season's (2019) frequencies for every judged season - no
    first goal of a judged match is read."""
    import power_check
    rows, report = build(log)
    warm = rows[rows["season"].isin(WARM) & rows["first"].notna()]
    rows = rows[rows["season"].isin(SEASONS)].copy()
    for code in LEAGUES:
        w = warm[warm["league"] == code]
        cnt = np.array([(w["first"] == o).sum() for o in sg.OUTCOMES], float) + 0.5
        for j, o in enumerate(sg.OUTCOMES):
            rows.loc[rows["league"] == code, f"C_{o}"] = cnt[j] / cnt.sum()
    keep = np.ones(len(rows), bool)
    for name in ("K", "M", "C"):
        keep &= rows[[f"{name}_{o}" for o in sg.OUTCOMES]].notna().all(axis=1).to_numpy()
    rows = rows[keep]
    cols = {n: rows[[f"{n}_{o}" for o in sg.OUTCOMES]].to_numpy(float) for n in ("K", "M", "C")}
    w = gd.week(rows["day"])
    out = {"rows": int(len(rows)), "join": report}
    for a, b in (("C", "K"), ("C", "M"), ("M", "K")):
        se = predicted_se3(cols[a], cols[b], (cols[a] + cols[b]) / 2, w)
        out[f"{b}_vs_{a}"] = {"predicted_se": se, "smallest_detectable_effect": power_check.mde(se, 0.05),
                              "mean_abs_change": float(np.abs(cols[b] - cols[a]).mean())}
    return out


def predicted_se3(p0, p1, q, events):
    """scripts/power_check.predicted_se for three outcomes (outcomes drawn
    from q; no outcome read) - as experiments/xg_form_test.py."""
    p0, p1, q = (np.clip(np.asarray(x, float), 1e-12, 1) for x in (p0, p1, q))
    dl = np.log(p0 / p1)
    e = (q * dl).sum(axis=1)
    v = (q * dl ** 2).sum(axis=1) - e ** 2
    t = pd.DataFrame({"g": list(events), "v": v, "c": e - e.mean()}).groupby("g").sum()
    return float(math.sqrt((t["v"] + t["c"] ** 2).sum()) / len(e))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the predicted SE from forecasts alone; no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan and the inputs (once, before the run)")
    ap.add_argument("--status", action="store_true", help="the ESPN files' counts (no forecast scored)")
    a = ap.parse_args(argv)
    if a.status:
        print(json.dumps(espn_counts(), indent=1))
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
    r = judged(rows)
    result = dict(judge(r, report, espn_counts()), generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps(result["verdict"]), json.dumps(result["arms"], default=float))


if __name__ == "__main__":
    main()
