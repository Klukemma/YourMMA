"""Do our picked sides' prices move between posting and kickoff? (F1-18)
One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-22, before this file computed the
price movement of any picked side.

  The question. The app picks from football-data.co.uk's pre-match average
  price (collected Friday or Tuesday afternoon). By kickoff the closing
  average has moved. Does the side the app picks move toward it (shorten)
  more, or less, than other sides posted at the same price? This is about
  timing - what the market learned after the pick was made - not about
  whether the picks win money; and Stake's prices are not these averages.

  The rows. Matches of the leagues in soccer_leagues' groups "top" and
  "europe" that soccer_leagues.SHIPPED measured, seasons 2019-2025 (the
  seasons with closing averages; the "extra" group has no pre-match price
  in its history, so it is left out), with all three pre-match averages
  (avg_h, avg_d, avg_a) and all three closing averages (avgc_h, avgc_d,
  avgc_a), and a finite shipped pick. No result is read.

  The pick. soccer_model.shipped_pick(frame, preds, leagues) over the
  history, preds = soccer_model.predict(frame, leagues=MODEL_LEAGUES) - the
  pick the app's Record tab is built from. The picked side is its most
  likely result (home, draw or away).

  The measure. Each side's no-vig probability (soccer_backtest.no_vig,
  margin removed in proportion) at the pre-match price, q_pre, and at the
  close, q_close. Drift = q_close - q_pre, in probability points (positive:
  the side shortened). The band baseline: within each group and half, the
  mean drift of every side (all three of every row) whose q_pre falls in
  the same band of width 0.05 (0-0.05, ..., 0.95-1). A picked side's
  excess drift = its drift minus its band's baseline.

  The halves. 2019-2021 and 2022-2025 (season labels as football-data.co.uk
  files them), never pooled.

  The rule, per group with at least 2,000 matches in each half: the mean
  excess drift of the picked sides, with a two-sided 95% interval (z =
  1.96) clustered by league and ISO week of the match date (one matchday's
  news moves several prices), with G/(G-1). A group's drift is CONSISTENT
  only if the interval excludes 0 in both halves with the same sign:
  "shortened" (positive) or "lengthened" (negative). Otherwise "no
  consistent drift measured".

  What the app says, one sentence per group on the Record tab, built from
  the result file: the group's word and both halves' numbers, always with
  "drift is about timing, not edge" and "Stake's prices differ from these
  averages". It ships whatever the verdict.

  Secondary, reported and never part of the rule: the raw (no baseline)
  drift of picked sides; the share of picked sides that shortened; each
  league's mean excess drift; the picked sides' excess drift where the
  pick and the pre-match favourite differ.

  Smallest detectable effect (G1-03: from --dry-run, which computes no
  picked side's drift. A placebo pick - one side of each row chosen at
  random, seed 0 - is scored with the same band baseline and clustering;
  its standard error is the noise a pick set of this size has; 80% power
  at the two-sided z = 1.96):
    top five           2019-2021: 0.095 points (SE 0.034; 5376 matches,
                       500 league-weeks); 2022-2025: 0.072 (SE 0.026; 7082, 702)
    other European     2019-2021: 0.055 points (SE 0.020; 16982, 1689);
                       2022-2025: 0.043 (SE 0.015; 23831, 2480)
  (probability points: 0.095 is a side moving from 50.000% to 50.095%).
  The kind "soccer price drift" has no past effects
  (scripts/registered/registry.json): no yardstick. A "no consistent
  drift" smaller than these is not evidence that the picks do not move.

  One run; the result file is never overwritten. The plan's text and the
  match archive are hashed into pick_drift_test_plan.sha256 at
  registration, and main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in pick_drift_test_plan.sha256 and main() refuses to
run if it moves.

  Run once, 2026-12-22 (plan sha256 9b499aacca35, registered 15:39:03Z;
  225 s). Result in pick_drift_test.json; 22 leagues.

  VERDICT: no consistent drift measured, in both groups. Mean excess drift
  of the picked side, probability points: top five +0.01 (95% -0.07 to
  +0.10, 5,376 picks) in 2019-2021 and +0.00 (-0.06 to +0.07, 7,082) in
  2022-2025; other European divisions +0.01 (-0.05 to +0.06, 16,982) and
  -0.01 (-0.05 to +0.04, 23,831). Every interval holds 0, and each is about
  as wide as the plan's smallest detectable effect, so a drift of that size
  is not ruled out. The Record tab shows each group's sentence
  (soccer_export.pick_drift -> performance.json "drift").

  Reported, never part of the rule: the raw drift of the picked sides
  (+0.16 and -0.08 points, top five; +0.09 and +0.06, other European) is
  the general drift of sides at those prices, which the band baseline
  removes; picked sides shortened 49-53% of the time. Not in
  scripts/registered/registry.json: the test is two-sided, with no
  "better" direction for a yardstick.

    python soccer/engine/experiments/pick_drift_test.py [--dry-run | --register]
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import soccer_backtest as bt  # noqa: E402
import soccer_data as sd  # noqa: E402
import soccer_leagues as sl  # noqa: E402

PLAN_FILE = Path(__file__).with_name("pick_drift_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
HALVES = {"2019-2021": (2019, 2021), "2022-2025": (2022, 2025)}
GROUPS = ("top", "europe")
MIN_MATCHES = 2000
BAND = 0.05
Z = 1.959964
POWER_Z = 0.841621
SIDES = ("h", "d", "a")
TIMING = "drift is about timing, not edge"
STAKE = "Stake's prices differ from these averages"


# ---------------------------------------------------------------- registration

def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    h = hashlib.sha256()
    for f in sorted((sd.DATA / "matches").rglob("*")):
        if f.is_file():
            h.update(str(f.relative_to(sd.DATA)).encode())
            h.update(f.read_bytes())
    return {"matches": h.hexdigest()}


def check_plan(path=PLAN_FILE, register=False):
    current, inputs = plan_sha256(), input_hashes()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        moved = [k for k, v in stored["inputs"].items() if inputs.get(k) != v]
        if moved:
            raise SystemExit(f"input files moved since registration: {moved}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of pick_drift_test plan_text() and of the match archive, written before the "
                      "run; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the rows

def leagues():
    return [c for g in GROUPS for c in sl.GROUPS[g] if c in sl.SHIPPED]


def picks(frame):
    """The shipped pick over the history: (frame p_h, p_d, p_a)."""
    import soccer_model as smod
    preds = smod.predict(frame, leagues=sl.MODEL_LEAGUES)
    blended, _ = smod.shipped_pick(frame, preds, leagues())
    return blended[["p_h", "p_d", "p_a"]]


def table(frame, pick):
    """One row per (match, side): group, half, league, week, q_pre, q_close,
    drift, band, picked - for the plan's rows."""
    pre, close = bt.no_vig(frame, "pre"), bt.no_vig(frame, "close")
    p = pick.to_numpy(float)
    ok = (frame["league"].isin(leagues()) & frame["season"].between(2019, 2025)
          & pre.notna().all(axis=1) & close.notna().all(axis=1) & np.isfinite(p).all(axis=1)).to_numpy()
    f = frame[ok]
    half = np.select([f["season"].between(*v) for v in HALVES.values()], list(HALVES), None)
    d = pd.to_datetime(f["date"])
    iso = d.dt.isocalendar()
    week = f["league"].astype(str) + ":" + iso["year"].astype(str) + "-" + iso["week"].astype(str)
    chosen = p[ok].argmax(axis=1)
    fav = pre[ok].to_numpy(float).argmax(axis=1)
    rows = []
    for k, s in enumerate(SIDES):
        qp, qc = pre[ok][f"p_{s}"].to_numpy(float), close[ok][f"p_{s}"].to_numpy(float)
        rows.append(pd.DataFrame({
            "match": f["match_id"].to_numpy(), "league": f["league"].to_numpy(),
            "group": f["league"].map(sl.group_of).to_numpy(), "half": half, "week": week.to_numpy(),
            "side": s, "q_pre": qp, "q_close": qc, "drift": qc - qp,
            "band": np.minimum((qp / BAND).astype(int), int(1 / BAND) - 1),
            "picked": chosen == k, "favourite": fav == k}))
    t = pd.concat(rows, ignore_index=True)
    base = t.groupby(["group", "half", "band"])["drift"].transform("mean")
    t["excess"] = t["drift"] - base
    return t


def clustered(x, groups):
    x = np.asarray(x, float)
    n = len(x)
    mean = float(x.mean())
    g = pd.Series(x - mean).groupby(np.asarray(groups)).sum()
    G = len(g)
    se = float(np.sqrt((g ** 2).sum() * G / (G - 1)) / n) if G > 1 else None
    lo = None if se is None else mean - Z * se
    hi = None if se is None else mean + Z * se
    return {"n": n, "clusters": G, "mean": mean, "se": se, "lo": lo, "hi": hi}


# ---------------------------------------------------------------- power (no picked drift)

def dry_run(t, seed=0):
    """The placebo's standard error per group and half: one random side a
    match, never the picked one's drift."""
    rng = np.random.default_rng(seed)
    one = t.groupby("match", sort=False).nth(0).index
    chosen = t.loc[one, "match"].to_frame()
    chosen["k"] = rng.integers(0, 3, size=len(chosen))
    side = chosen.set_index("match")["k"].map(dict(enumerate(SIDES)))
    plc = t[t["side"].to_numpy() == side.reindex(t["match"]).to_numpy()]
    out = {}
    for g in GROUPS:
        for h in HALVES:
            m = plc[(plc["group"] == g) & (plc["half"] == h)]
            r = clustered(m["excess"], m["week"])
            out[f"{g} {h}"] = {"matches": r["n"], "clusters": r["clusters"], "predicted_se": r["se"],
                               "mde": (Z + POWER_Z) * r["se"]}
    return out


# ---------------------------------------------------------------- the run

def judge(t):
    picked = t[t["picked"]]
    out = {}
    for g in GROUPS:
        halves, per_league = {}, {}
        for h in HALVES:
            m = picked[(picked["group"] == g) & (picked["half"] == h)]
            r = clustered(m["excess"], m["week"]) if len(m) else {"n": 0}
            r["raw"] = float(m["drift"].mean()) if len(m) else None
            r["shortened_share"] = float((m["drift"] > 0).mean()) if len(m) else None
            dis = m[~m["favourite"]]
            r["not_the_favourite"] = clustered(dis["excess"], dis["week"]) if len(dis) > 1 else {"n": int(len(dis))}
            halves[h] = r
        for c, m in picked[picked["group"] == g].groupby("league"):
            per_league[c] = {"n": int(len(m)), "excess": float(m["excess"].mean())}
        enough = all(halves[h].get("n", 0) >= MIN_MATCHES for h in HALVES)
        signs = {h: (1 if halves[h]["lo"] > 0 else -1 if halves[h]["hi"] < 0 else 0)
                 for h in HALVES if halves[h].get("se") is not None}
        consistent = enough and len(signs) == len(HALVES) and len(set(signs.values())) == 1 and 0 not in signs.values()
        word = ("shortened" if consistent and list(signs.values())[0] > 0 else
                "lengthened" if consistent else "no consistent drift measured")
        out[g] = {"name": sl.GROUP_NAMES[g], "halves": halves, "per_league": per_league,
                  "enough_matches": enough, "consistent": bool(consistent), "word": word}
    return out


def sentence(group):
    """The Record tab's sentence for one group, from the result file."""
    h = group["halves"]
    name = group["name"][0].upper() + group["name"][1:]

    def pts(r):
        return (f"{r['mean'] * 100:+.2f} points (95% {r['lo'] * 100:+.2f} to {r['hi'] * 100:+.2f}, "
                f"{r['n']:,} picks)")
    halves = "; ".join(f"{k}: {pts(v)}" for k, v in h.items() if v.get("se") is not None)
    if group["consistent"]:
        head = (f"{name}: from the posted price to kickoff, our picked sides "
                f"{group['word']} more than other sides posted at the same price")
    elif not group["enough_matches"]:
        head = f"{name}: too few matches to measure drift"
    else:
        head = f"{name}: no consistent drift measured between the posted price and kickoff"
    return f"{head} ({halves}). {TIMING[0].upper() + TIMING[1:]}; {STAKE}."


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the placebo's power only; no picked side's drift")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    t0 = time.time()
    frame = sd.load_matches(leagues="all")
    if a.dry_run:
        # The placebo needs no pick: every side's drift and band, picked unread.
        t = table(frame, pd.DataFrame(np.ones((len(frame), 3)), index=frame.index, columns=["p_h", "p_d", "p_a"]))
        print(json.dumps(dry_run(t), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    t = table(frame, picks(frame))
    groups = judge(t)
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "z": Z, "band": BAND,
              "leagues": leagues(), "groups": groups,
              "sentences": {g: sentence(v) for g, v in groups.items()},
              "seconds": round(time.time() - t0, 1), "plan_sha256": stored["sha256"],
              "plan_registered_at": stored["registered_at"], "inputs": stored["inputs"], "plan": plan_text()}
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    for g, s in result["sentences"].items():
        print(g, "-", s)


if __name__ == "__main__":
    main()
