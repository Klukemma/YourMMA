"""Does ESPN's one book price beat the model alone before football-data.co.uk
posts its own? (E1-04) One pre-registered test, run once, prospective.

PRE-REGISTERED PLAN - written 2026-12-23, before any ESPN price was scored
against a result.

  The question. Between football-data.co.uk's postings (Tuesday and Friday
  afternoons) the app's pick is the model alone. ESPN's scoreboard, which
  the run already reads, carries one book's home/draw/away price for about
  half the events (DraftKings' moneyline, or Bet 365's), kept since
  2026-12-22 with the moment it was seen (soccer/data/odds_history, kinds
  "espn" and, since E1-04, "espn-ou"). Would that price, with its margin
  removed, have been a better forecast than the model alone in that window?

  The rows. Every pick in the prediction log (soccer_log.load) that is not
  void and is graded on football-data.co.uk's own result (final.result H,
  D or A and not provisional), whose kickoff is on or after 2027-01-01 (the
  football-data.co.uk price archive, kind "fd", is in place for every match
  from then on), and that has an ESPN price seen at least 12 hours before
  football-data.co.uk's posting of the match. Posting: the first "fd"
  archive row of the match (league, home, away and the UK date of its
  kickoff) with all three average prices; a match football-data.co.uk never
  priced before kickoff is posted at its kickoff. The ESPN price: the last
  "espn" row of the match (same key) seen at least 12 hours before that
  posting; where two books are on file at that moment, DraftKings'.
  Matched on the clubs as football-data.co.uk names them and the UK date;
  every row on both sides is kept exactly as on file.

  The forecasts. ESPN: 1/price for each outcome, divided by their sum (the
  margin removed in proportion; no recalibration - DraftKings' wider margin
  gets its own fit only after 3,000 archived matches, never
  football-data.co.uk's weights). The model alone: the pick's logged
  "model" chances (p_h, p_d, p_a), the shots-based ratings never fed a
  price, as last logged before the pick froze.

  The rule. Run only once at least 1,000 such matches are settled
  (main() refuses before). Per match, d = log loss(ESPN) - log loss(model
  alone); mean d with a two-sided 95% interval (z = 1.96) clustered by the
  ISO week of the kickoff, with G/(G-1). PASS only if BOTH:
    (a) the interval's upper bound is below 0, and
    (b) ESPN's chances are calibrated: for each outcome (home, draw, away),
        in each tercile of ESPN's chance for it (cut at the 1/3 and 2/3
        quantiles over the rows), |mean chance - share that happened| is
        at most 0.02.
  Otherwise FAIL, and the pick between postings stays the model alone.

  Reported beside, never part of the rule: per league group (top five,
  other European, extra leagues) the same d with its interval and n (the
  README's promise of "per league group on at least 150 matches": a group
  under 150 is marked too few); ESPN's coverage per league (the share of
  the rows' logged picks with an ESPN price seen 12 h before posting, over
  every non-void settled pick from 2027-01-01); and, on matches whose pick
  was football-data.co.uk's price, ESPN's log loss minus that pick's (the
  gap to football-data.co.uk, expected positive).

  What ships on a pass (a later change, measured by this file): a basis
  "ESPN price (<book>, est.)" replaces the model alone from the first ESPN
  price seen to football-data.co.uk's posting, falling back to the model
  alone where no block is present; "est." because no fit of it was ever
  measured. On a fail, nothing changes and the record says so.

  Smallest detectable effect (G1-03: from --dry-run, which reads no result:
  the paired difference's standard error predicted from the forecasts alone
  (predicted_se3, the three-way form of scripts/power_check.predicted_se),
  outcomes drawn from ESPN's own no-margin chances, clustered by kickoff
  week. On the 100 logged matches with an ESPN price on file at
  registration seen at least 12 h before kickoff (DraftKings only; kickoffs
  2026-12-23 to 2026-12-30, two weeks), any window): predicted SE 0.0123
  per match at n = 100, so about 0.0039 at 1,000 (the SE scaled by
  sqrt(100/1000), the weeks assumed to grow with the matches); smallest
  detectable effect 2.80 x 0.0039 = 0.011 log loss. The
  market-v-model gap measured on the backtest is 0.011-0.021, so the test
  can see the gap it expects, at the edge for the small end. The kind
  "soccer ESPN price v model" has no past effects in
  scripts/registered/registry.json: no yardstick. Rule (b) is noisy at
  this size - a tercile of about 333 matches has a sampling SE of about
  2.7 points at a chance near 0.45 - so a fail on (b) alone is not
  evidence that ESPN's price is miscalibrated.

  One run; the result file is never overwritten. The plan's text is hashed
  into espn_price_test_plan.sha256 at registration (the rows do not exist
  yet, so no input file is hashed) and main() refuses to run if it moves.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in espn_price_test_plan.sha256 and main() refuses to
run if it moves.

    python soccer/engine/experiments/espn_price_test.py [--dry-run | --register | --status]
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
sys.path.insert(0, str(ENGINE.parents[1] / "shared"))
import odds_history  # noqa: E402
import soccer_data as sd  # noqa: E402
import soccer_leagues as slg  # noqa: E402
import soccer_log as sl  # noqa: E402

PLAN_FILE = Path(__file__).with_name("espn_price_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
FROM = "2027-01-01"
LEAD = pd.Timedelta(hours=12)
MIN_ROWS = 1000
MIN_GROUP = 150
CAL_TOL = 0.02
Z = 1.959964
POWER_Z = 0.841621
SIDES = ("h", "d", "a")
OUTCOME = {"H": 0, "D": 1, "A": 2}
PRICES = sd.DATA / "odds_history"


# ---------------------------------------------------------------- registration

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
    stored = {"sha256": current, "inputs": {},
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of espn_price_test plan_text(), written before any row existed (a prospective "
                      "test: no input file to hash); main() refuses to run if it moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the rows

def uk_day(t):
    return pd.Timestamp(t).tz_convert("Europe/London").strftime("%Y-%m-%d") if pd.Timestamp(t).tzinfo \
        else pd.Timestamp(t).tz_localize("UTC").tz_convert("Europe/London").strftime("%Y-%m-%d")


def archive(kind, root=PRICES):
    """Every season's rows of one odds_history kind, with a match key."""
    parts = [odds_history.season_frame(root, int(d.name), kind) for d in sorted(Path(root).glob("*"))
             if d.is_dir() and d.name.isdigit()]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["key", "seen_at"])
    t = pd.concat(parts, ignore_index=True)
    t["seen_at"] = pd.to_datetime(t["seen_at"], utc=True)
    t["key"] = [(lg, h, a, uk_day(k)) for lg, h, a, k in zip(t["league"], t["home"], t["away"], t["kickoff"])]
    return t


def pick_key(p):
    return (p["league"], p["home"], p["away"], uk_day(p["kickoff"]))


def no_vig(prices):
    inv = 1 / np.asarray(prices, float)
    return inv / inv.sum()


def espn_at(espn, key, before):
    """The ESPN price of a match last seen at or before `before`
    (DraftKings' where two books were seen then), or None."""
    m = espn[(espn["key"] == key) & (espn["seen_at"] <= before)] if len(espn) else espn
    if not len(m):
        return None
    last = m[m["seen_at"] == m["seen_at"].max()]
    dk = last[last["book"] == "DraftKings"]
    r = (dk if len(dk) else last).iloc[-1]
    return {"book": r["book"], "seen_at": r["seen_at"],
            "p": no_vig([r["home_dec"], r["draw_dec"], r["away_dec"]])}


def posting(fd, key, kickoff):
    """football-data.co.uk's first posting of all three averages, else the kickoff."""
    m = fd[(fd["key"] == key)] if len(fd) else fd
    if len(m):
        m = m[m[["avg_h", "avg_d", "avg_a"]].notna().all(axis=1)]
    return m["seen_at"].min() if len(m) else pd.Timestamp(kickoff)


def rows(log, espn, fd, settled=True, since=FROM):
    """The plan's rows: one dict per match (no outcome read when settled is
    False - the dry run)."""
    out = []
    for p in log["picks"].values():
        if p.get("void") or not p.get("kickoff") or not p.get("model"):
            continue
        kick = pd.Timestamp(p["kickoff"])
        kick = kick if kick.tzinfo else kick.tz_localize("UTC")
        if since and kick < pd.Timestamp(since, tz="UTC"):
            continue
        if settled:
            fin = p.get("final") or {}
            if fin.get("result") not in OUTCOME or fin.get("provisional"):
                continue
        key = pick_key(p)
        post = posting(fd, key, kick)
        e = espn_at(espn, key, post - LEAD)
        if e is None:
            continue
        model = np.array([p["model"][f"p_{s}"] for s in SIDES], float)
        mk = p.get("market") or {}
        fdp = np.array([mk.get(f"p_{s}") for s in SIDES], float) if mk and p.get("basis") in (
            "recalibrated", "raw") and all(mk.get(f"p_{s}") is not None for s in SIDES) else None
        out.append({"match_id": p["match_id"], "league": p["league"], "group": slg.group_of(p["league"]),
                    "week": f"{kick.isocalendar()[0]}-{kick.isocalendar()[1]}", "espn": e["p"], "book": e["book"],
                    "model": model, "fd": fdp,
                    "y": OUTCOME[p["final"]["result"]] if settled else None})
    return out


# ---------------------------------------------------------------- statistics

def predicted_se3(p0, p1, q, events):
    """The predicted standard error of mean(loss(p1) - loss(p0)) over
    three-way forecasts, outcomes drawn from q, rows resampled by event -
    scripts/power_check.predicted_se for three outcomes. Reads no outcome."""
    p0, p1, q = (np.clip(np.asarray(x, float), 1e-12, 1) for x in (p0, p1, q))
    d = np.log(p0 / p1)                       # loss(p1) - loss(p0) when that outcome happens
    e = (q * d).sum(axis=1)
    v = (q * d ** 2).sum(axis=1) - e ** 2
    t = pd.DataFrame({"g": list(events), "v": v, "c": e - e.mean()}).groupby("g").sum()
    return float(math.sqrt((t["v"] + t["c"] ** 2).sum()) / len(e))


def clustered(x, groups):
    x = np.asarray(x, float)
    n, mean = len(x), float(np.mean(x))
    g = pd.Series(x - mean).groupby(np.asarray(groups)).sum()
    G = len(g)
    se = float(np.sqrt((g ** 2).sum() * G / (G - 1)) / n) if G > 1 else None
    return {"n": n, "weeks": G, "mean": mean, "se": se,
            "lo": None if se is None else mean - Z * se, "hi": None if se is None else mean + Z * se}


def loss(p, y):
    return -np.log(np.clip(np.asarray(p, float)[np.arange(len(y)), y], 1e-12, 1))


def calibration(p, y):
    """Per outcome and tercile of the chance: mean chance, share happened, n."""
    out = {}
    for k, s in enumerate(SIDES):
        c = p[:, k]
        cuts = np.quantile(c, [1 / 3, 2 / 3])
        band = np.digitize(c, cuts)
        out[s] = []
        for b in range(3):
            sel = band == b
            if sel.any():
                said, hap = float(c[sel].mean()), float((y[sel] == k).mean())
                out[s].append({"tercile": b + 1, "n": int(sel.sum()), "said": said, "happened": hap,
                               "gap": hap - said, "within": abs(hap - said) <= CAL_TOL})
    return out


def judge(rs, coverage=None):
    espn = np.array([r["espn"] for r in rs])
    model = np.array([r["model"] for r in rs])
    y = np.array([r["y"] for r in rs], int)
    d = loss(espn, y) - loss(model, y)
    pooled = clustered(d, [r["week"] for r in rs])
    cal = calibration(espn, y)
    a = pooled["hi"] is not None and pooled["hi"] < 0
    b = all(t["within"] for s in cal.values() for t in s)
    groups = {}
    for g in slg.GROUPS:
        sel = np.array([r["group"] == g for r in rs])
        if sel.sum() > 1:
            groups[g] = dict(clustered(d[sel], [r["week"] for r, s in zip(rs, sel) if s]),
                             enough=bool(sel.sum() >= MIN_GROUP))
    both = np.array([r["fd"] is not None for r in rs])
    gap = None
    if both.sum() > 1:
        fdp = np.array([r["fd"] for r, s in zip(rs, both) if s])
        gap = clustered(loss(espn[both], y[both]) - loss(fdp, y[both]), [r["week"] for r, s in zip(rs, both) if s])
    return {"verdict": "PASS" if a and b else "FAIL", "rule_a_interval_below_zero": bool(a),
            "rule_b_calibrated": bool(b), "pooled": pooled, "calibration": cal, "by_group": groups,
            "gap_to_football_data": gap, "coverage": coverage,
            "books": pd.Series([r["book"] for r in rs]).value_counts().to_dict()}


def coverage_of(log, rs, since=FROM):
    have = {r["match_id"] for r in rs}
    per = {}
    for p in log["picks"].values():
        fin = p.get("final") or {}
        if p.get("void") or fin.get("result") not in OUTCOME or fin.get("provisional") or not p.get("kickoff"):
            continue
        if pd.Timestamp(p["kickoff"]) < pd.Timestamp(since, tz="UTC"):
            continue
        c = per.setdefault(p["league"], [0, 0])
        c[0] += 1
        c[1] += p["match_id"] in have
    return {lg: {"settled": a, "with_espn": b, "share": b / a} for lg, (a, b) in sorted(per.items())}


# ---------------------------------------------------------------- the run

def dry_run(log, espn, fd):
    """The predicted SE on the logged matches with an ESPN price on file, any
    window, no result read."""
    rs = rows(log, espn, fd, settled=False, since=None)
    if not rs:
        return {"matches": 0}
    e = np.array([r["espn"] for r in rs])
    m = np.array([r["model"] for r in rs])
    se = predicted_se3(m, e, e, [r["week"] for r in rs])
    at = se * math.sqrt(len(rs) / MIN_ROWS)
    return {"matches": len(rs), "weeks": len({r["week"] for r in rs}), "predicted_se": se,
            "predicted_se_at_1000": at, "mde_at_1000": (Z + POWER_Z) * at,
            "books": pd.Series([r["book"] for r in rs]).value_counts().to_dict()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the predicted SE only; no result read")
    ap.add_argument("--register", action="store_true", help="hash the plan (once, before the run)")
    ap.add_argument("--status", action="store_true", help="how many settled rows exist (no result read)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    log, espn, fd = sl.load(), archive("espn"), archive("fd")
    if a.dry_run:
        print(json.dumps(dry_run(log, espn, fd), indent=1, default=str))
        return
    if a.status:
        print(json.dumps({"settled_rows": len(rows(log, espn, fd)), "needed": MIN_ROWS}, indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    t0 = time.time()
    rs = rows(log, espn, fd)
    if len(rs) < MIN_ROWS:
        raise SystemExit(f"{len(rs)} settled rows of the {MIN_ROWS} the plan needs: not yet")
    result = dict(judge(rs, coverage_of(log, rs)), generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  rows=len(rs), seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"], json.dumps(result["pooled"], default=float))


if __name__ == "__main__":
    main()
