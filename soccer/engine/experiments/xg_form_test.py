"""Does football-data.co.uk's expected goals make the model's form measure
better? (E1-19) One pre-registered test, prospective, run once after
2027-28.

PRE-REGISTERED PLAN - written 2026-12-23, before any forecast with
expected goals was computed or scored.

  The question. football-data.co.uk began publishing each side's expected
  goals (HxG, AxG; its method is not stated) in 2026-27 for some divisions.
  The model alone (experiments/shots_ratings.py) measures what a club
  produced by a mix of goals, shots on target and shots (weights 0.35 /
  0.30 / 0.20, each part in goals). Would giving expected goals half of the
  shots-on-target and shots share make its forecasts better?

  The candidate, fixed now and never tuned. The shipped ratings with
  shots_ratings' xg_weights = (0.35, 0.15, 0.10, 0.25): goals 0.35, shots on
  target 0.15, shots 0.10 and expected goals 0.25 (in goals already: no
  conversion rate), for a result that carries both sides' expected goals in
  a league-season whose results so far, that day's included, carry them on
  at least 95% of rows (xg_share 0.95); every other result exactly as
  shipped. Point in time like the rest: a match on day D is predicted from
  results on earlier days only. Corners are not used; the referee is not
  stored.

  The yardstick. The same ratings with every parameter as shipped at the
  look, xg_weights off - so the difference is expected goals alone, whatever
  else the model has gained by then.

  The run. Both computed by shots_ratings.predict_leagues on the snapshot
  of every league (soccer_data.load_matches(leagues="all")) at the look,
  numbers for the 22 European divisions (soccer_data.MAIN), England's pool
  as soccer_leagues.ENGLAND_POOL says at the look.

  The rows. Every match of seasons 2026 (2026-27) and 2027 (2027-28) in
  those divisions with a result, in a league-season whose results at the
  look carry both sides' expected goals on at least 95% of rows, whose two
  clubs have each played at least 5 earlier-dated matches of that
  league-season (the warm-up), and for which both forecasts exist.

  The measure. Per match d = log loss of the candidate's home/draw/away
  chances less the yardstick's, on the result. Mean d over the rows, its
  standard error clustered by ISO week of the match date (both seasons'
  weekends move together), 95% bounds mean +- 1.96 SE.

  The rule. PASS when there are at least 1,500 rows AND the upper 95% bound
  of mean d is below 0. Anything else fails, fewer than 1,500 rows
  included ("too few" - expected goals withdrawn or never on 95% of a
  league's rows). Reported beside it, deciding nothing: n and mean d per
  division and per group (the top five; the other 17), the over/under 2.5
  goals log loss difference the same way, and each league-season's xG
  coverage.

  One look. main() refuses to run before 2028-07-01 (UTC) and refuses if
  the result file exists; it is run once, then, on the snapshot of that day.
  No interim look: --status prints row counts only, never a loss.

  If it passes: the candidate's weights ship for the divisions where the
  95% rule holds, the league card and README say the expected-goals source's
  method is unknown and that the backtest of those divisions was measured
  without it. If it fails: nothing in the model changes; the columns stay
  stored; the README says it failed, with these numbers.

  Smallest detectable effect: 0.0019 a match in log loss at 5,000 rows
  (0.0016 at 7,000), at 80% power and 5% two-sided - from --dry-run, which
  computes no expected-goals forecast and reads no result: the predicted
  standard error (power_check's formula, three outcomes, clustered by
  week) of a stand-in candidate on DEV (2014-2015, the 22 divisions, 7,491
  rows with shots on target and the warm-up) that moves the same 0.25
  share from shots onto goals: SE 0.00055 there, 0.00067 scaled to 5,000
  rows, 0.00057 to 7,000. A stand-in that moves forecasts more than
  expected goals likely would (mean change 0.011 a chance), so likely a
  conservative figure. The approved plan guessed a standard error near
  0.0004 against a plausible gain of 0.001: at these figures a real gain of
  0.001 would pass less than half the time. Registered all the same, as
  approved: a failure here says "not shown", not "no gain".

POST-REGISTRATION NOTES - below this line; the hashed plan ends above.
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

import soccer_data as sd                        # noqa: E402
from experiments import shots_ratings as sr     # noqa: E402

PLAN_START = "PRE-REGISTERED PLAN"
PLAN_END = "POST-REGISTRATION NOTES"
PLAN_FILE = Path(__file__).with_name("xg_form_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")

CANDIDATE = dict(xg_weights=(0.35, 0.15, 0.10, 0.25), xg_share=0.95)
SEASONS = (2026, 2027)
LOOK = pd.Timestamp("2028-07-01", tz="UTC")
WARM = 5
SHARE = 0.95
MIN_ROWS = 1500
Z = 1.959964
OUTCOME = {"H": 0, "D": 1, "A": 2}


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def check_plan(path=PLAN_FILE, register=False):
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": {"candidate": CANDIDATE},
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of xg_form_test plan_text(), written before any expected-goals forecast existed "
                      "(a prospective test: no input file to hash); main() refuses to run if it moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the rows

def coverage(m, seasons=SEASONS):
    """Per league-season of `seasons` in the 22 divisions: results, results
    with both sides' expected goals, and whether that is >= SHARE."""
    done = m[m["league"].isin(sd.MAIN) & m["season"].isin(seasons) & m["result"].notna()]
    out = {}
    for (lg, s), g in done.groupby(["league", "season"]):
        n = int(len(g))
        x = int((g["hxg"].notna() & g["axg"].notna()).sum()) if "hxg" in g else 0
        out[f"{lg} {int(s)}"] = {"league": lg, "season": int(s), "results": n, "with_xg": x,
                                 "qualifies": bool(n and x >= SHARE * n)}
    return out


def warmed(m, warm=WARM):
    """True where both clubs have played `warm` earlier-dated matches (with a
    result) of the league-season: point in time, a day's matches never count
    for each other."""
    done = m[m["result"].notna()]
    key = (done["league"].astype(str) + "|" + done["season"].astype(str)).to_numpy()
    side = pd.DataFrame({"i": np.r_[done.index, done.index], "club": np.r_[done["home"], done["away"]],
                         "key": np.r_[key, key], "date": np.r_[done["date"], done["date"]]})
    side = side.sort_values(["key", "club", "date"], kind="stable")
    side["before"] = side.groupby(["key", "club"]).cumcount() - side.groupby(["key", "club", "date"]).cumcount()
    return (side.groupby("i")["before"].min().reindex(m.index) >= warm).to_numpy()


def rows(m, base, cand, cov):
    """The scored rows: frame with league, season, date, y, and both
    forecasts (p_h, p_d, p_a, p_o25 each)."""
    ok = {(v["league"], v["season"]) for v in cov.values() if v["qualifies"]}
    keep = (m["league"].isin(sd.MAIN) & m["season"].isin(SEASONS) & m["result"].isin(list(OUTCOME))
            & pd.Series([(a, int(b)) in ok for a, b in zip(m["league"], m["season"])], index=m.index))
    keep &= pd.Series(warmed(m), index=m.index)
    cols = ["p_h", "p_d", "p_a"]
    keep &= base[cols].notna().all(axis=1) & cand[cols].notna().all(axis=1)
    r = m.loc[keep, ["league", "season", "date", "result", "hg", "ag"]].copy()
    for c in ["p_h", "p_d", "p_a", "p_o25"]:
        r[f"base_{c}"] = base.loc[keep, c]
        r[f"cand_{c}"] = cand.loc[keep, c]
    return r


def week(dates):
    d = pd.to_datetime(dates)
    return (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d").to_numpy()


def clustered(x, groups):
    x = np.asarray(x, float)
    n = len(x)
    if not n:
        return {"n": 0, "weeks": 0, "mean": None, "se": None, "lo": None, "hi": None}
    mean = float(np.mean(x))
    g = pd.Series(x - mean).groupby(np.asarray(groups)).sum()
    G = len(g)
    se = float(np.sqrt((g ** 2).sum() * G / (G - 1)) / n) if G > 1 else None
    return {"n": n, "weeks": G, "mean": mean, "se": se,
            "lo": None if se is None else mean - Z * se, "hi": None if se is None else mean + Z * se}


def losses(r):
    y = r["result"].map(OUTCOME).to_numpy()
    idx = np.arange(len(r))
    pb = np.clip(r[["base_p_h", "base_p_d", "base_p_a"]].to_numpy(float)[idx, y], 1e-12, 1)
    pc = np.clip(r[["cand_p_h", "cand_p_d", "cand_p_a"]].to_numpy(float)[idx, y], 1e-12, 1)
    d = -np.log(pc) + np.log(pb)
    over = (r["hg"].astype(float) + r["ag"].astype(float) > 2.5).to_numpy()
    ob = np.clip(np.where(over, r["base_p_o25"], 1 - r["base_p_o25"]).astype(float), 1e-12, 1)
    oc = np.clip(np.where(over, r["cand_p_o25"], 1 - r["cand_p_o25"]).astype(float), 1e-12, 1)
    return d, -np.log(oc) + np.log(ob)


def judge(r, cov):
    d, o = losses(r)
    w = week(r["date"])
    pooled = clustered(d, w)
    passed = pooled["n"] >= MIN_ROWS and pooled["hi"] is not None and pooled["hi"] < 0
    verdict = "PASS" if passed else ("FAIL (too few rows)" if pooled["n"] < MIN_ROWS else "FAIL")
    per = {}
    for lg in sorted(set(r["league"])):
        s = (r["league"] == lg).to_numpy()
        per[lg] = {"n": int(s.sum()), "mean": float(d[s].mean())}
    groups = {}
    for name, members in (("top", list(sd.TOP)), ("europe", [c for c in sd.MAIN if c not in sd.TOP])):
        s = r["league"].isin(members).to_numpy()
        groups[name] = clustered(d[s], w[s])
    return {"verdict": verdict, "rule": f"n >= {MIN_ROWS} and upper 95% bound of mean d < 0",
            "pooled": pooled, "by_group": groups, "by_league": per,
            "over_under_25": clustered(o[~np.isnan(o)], w[~np.isnan(o)]), "coverage": cov}


def forecasts(m, england):
    base = sr.predict_leagues(m, list(sd.MAIN), england=england)
    cand = sr.predict_leagues(m, list(sd.MAIN), england=england, **CANDIDATE)
    return base, cand


# ---------------------------------------------------------------- the dry run

def predicted_se3(p0, p1, q, events):
    """scripts/power_check.predicted_se for three outcomes (outcomes drawn
    from q; no outcome read)."""
    p0, p1, q = (np.clip(np.asarray(x, float), 1e-12, 1) for x in (p0, p1, q))
    dl = np.log(p0 / p1)
    e = (q * dl).sum(axis=1)
    v = (q * dl ** 2).sum(axis=1) - e ** 2
    t = pd.DataFrame({"g": list(events), "v": v, "c": e - e.mean()}).groupby("g").sum()
    return float(math.sqrt((t["v"] + t["c"] ** 2).sum()) / len(e))


def dry_run():
    """The stand-in on DEV: the same 0.25 share moved from shots onto goals
    (expected goals := goals), 2014-2015, the 22 divisions, rows with shots
    on target and the warm-up. Forecasts only; the SE scaled to the planned
    rows."""
    import power_check
    import soccer_leagues as slg
    m = sd.load_matches(leagues="all")
    m = m[m["season"] <= 2015].copy()
    m["hxg"], m["axg"] = m["hg"], m["ag"]
    t0 = time.time()
    base, cand = forecasts(m, slg.ENGLAND_POOL)
    keep = (m["league"].isin(sd.MAIN) & m["season"].isin([2014, 2015]) & m["hst"].notna() & m["ast"].notna()
            & pd.Series(warmed(m), index=m.index) & base["p_h"].notna() & cand["p_h"].notna())
    cols = ["p_h", "p_d", "p_a"]
    p0, p1 = base.loc[keep, cols].to_numpy(), cand.loc[keep, cols].to_numpy()
    se = predicted_se3(p0, p1, (p0 + p1) / 2, week(m.loc[keep, "date"]))
    n = int(keep.sum())
    out = {"stand_in": "expected goals := goals on DEV 2014-2015 (rows with shots on target)", "rows": n,
           "predicted_se": se, "mean_abs_change": float(np.abs(p1 - p0).mean()), "seconds": round(time.time() - t0, 1)}
    for planned in (5000, 7000):
        s = se * math.sqrt(n / planned)
        out[f"at_{planned}"] = {"se": s, "smallest_detectable_effect": power_check.mde(s, 0.05)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the predicted SE of a stand-in on DEV; no result read")
    ap.add_argument("--register", action="store_true", help="hash the plan (once, before the run)")
    ap.add_argument("--status", action="store_true", help="each league-season's coverage (no loss computed)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1, default=float))
        return
    m = sd.load_matches(leagues="all")
    cov = coverage(m)
    if a.status:
        print(json.dumps(cov, indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    if pd.Timestamp.now(tz="UTC") < LOOK:
        raise SystemExit(f"the one look is on or after {LOOK:%Y-%m-%d}: not yet")
    import soccer_leagues as slg
    t0 = time.time()
    base, cand = forecasts(m, slg.ENGLAND_POOL)
    r = rows(m, base, cand, cov)
    result = dict(judge(r, cov), generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"], json.dumps(result["pooled"], default=float))


if __name__ == "__main__":
    main()
