"""C1-02: v3's MEDIUM (the pick's-team scorer and the OVER), judged on
Stake's own quotes. One pre-registered test in two steps, each run once.

PRE-REGISTERED PLAN - written 2026-12-23, before any v3 ticket was replayed
or graded and before any quote of a v3 slip was typed.

  The question. nfl_sgp3.py changes MEDIUM only: its TD from the pick's
  team (none: no MEDIUM), and the OVER in its third slot unless the
  UNDER's no-vig chance beats the OVER's by more than 0.05 (UNDER_BY).
  Such a slip lands more often, but Stake's bet builder shortens linked
  slips, so it may pay less. v3's MEDIUM is worth more than v2's in the
  same game when hit_v3 x quote_v3 > hit_v2 x quote_v2, that is when
  quote_v3 / quote_v2 > hit_v2 / hit_v3. The quotes are Stake's fixed
  prices, typed on the phone; the hit rates come from the replay.

  What was seen before. The approved spec's recount on v2's replay: MEDIUM
  with a pick's-team TD and the OVER hit 24.0% (n 513), with the UNDER
  18.8% (n 356), with the other team's TD about 9% (n 77) - so the replay
  below is not free of prior exposure, and it alone can never ship v3.

  STEP 1, the replay (--replay; report-only but for the bar it sets). Every
  game of nfl_sgp2_backtest's records (the same point-in-time legs, picks
  and grading as v2's replay), seasons 2014-2025, built by nfl_sgp2 and by
  nfl_sgp3 with v2's bars. A game is CHANGED where v3's MEDIUM differs from
  v2's (nfl_sgp3.medium_shadow). Over the changed games where both MEDIUMs
  are built and both are decided (won or lost; one row per game):
    R  = hit_v2 / hit_v3, the two hit rates on the same games;
    SE = the linearised standard error of R over games
         (d = (y2 - R y3) / mean(y3), sd(d) / sqrt(n));
    BAR = R + 1.96 SE, the end of R's 95% interval least favourable to v3.
  BAR is written to sgp3_medium_replay.json once and never recomputed.
  Reported beside it, deciding nothing: the count of changed games by what
  moved (the TD's team, the total's side, both, v3 unbuilt), the hit rates
  with Wilson intervals and mean product chances, the same per period
  (2014-2019, 2020-2025), v2 MEDIUM's hit rate by shape (TD own/other x
  OVER/UNDER), how many LARGE and SMALL tickets change (LARGE through the
  use cap; SMALL should be none).

  STEP 2, the decision (--decide FILE; run once). FILE is the phone's quote
  journal as its Copy button gives it (a JSON list of entries; nothing on
  the phone is sent anywhere, so the owner saves it). A PAIR is a v3 entry
  (version sgp-v3) whose `pair` names a v2 MEDIUM entry of the same game,
  both with a quote parsed to decimal odds above 1, both typed before that
  game's kickoff; one pair per game (the last typed). RATIO = decimal v3 /
  decimal v2. The decision waits for at least 15 pairs (MIN_PAIRS); --decide
  refuses with fewer and writes nothing. Then:
    v3 REPLACES v2's MEDIUM  if the median RATIO over the pairs > BAR;
    else v2's MEDIUM stays and the v3 slip is no longer shown.
  2026 and later live hit rates of the logged v3 shadows are reported in
  the result, and decide nothing (about 25 changed tickets a season).

  Smallest detectable effect. --dry-run (legs and product chances only, no
  outcome) predicts R's standard error from the product chances of the
  changed games' MEDIUMs: SE ~ R sqrt((1-p2)/(n p2) + (1-p3)/(n p3)), so
  the bar sits about 1.96 SE above R, and a v3 whose true price ratio is
  above R by less than (1.96 + 0.84) SE cannot be expected to clear it 80%
  of the time: predicted SE 0.163 on 380 changed games with both MEDIUMs
  built, smallest detectable effect 0.458 of a ratio. The formula treats
  a game's two tickets as independent; they share their result leg, so the
  real SE is likely smaller. The median of 15 quotes adds its own spread,
  unknown until quotes are typed. So a v3 that fails is not
  evidence that Stake prices its slips fairly; only that 15 quotes did not
  clear a bar the replay's own uncertainty raises.

  What would make this wrong. The replay's TD chances are walk-forward
  but its candidates all took a snap (nfl_sgp.KNOWN_BIAS), lifting both hit
  rates; the ratio is less affected than either rate. The quotes are the
  owner's, typed when he looked; prices move before kickoff.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes.

  STEP 1 run once, 2026-12-23 (plan c9c93036e9f8, registered
  2026-12-23T11:39:29Z, pushed before the run). Result in
  sgp3_medium_replay.json.
    3,295 games of 2014-2025; MEDIUM built by v2 in 958, by v3 in 957.
    CHANGED 381: the total's side 318, the TD's team 23, both 39, v3
    unbuilt 1 (no TD on the pick's team at the floor).
    Both built and decided, 380 games: v2 hit 16.8% (64), v3 23.2% (88);
    mean product chance 18.2% and 17.4%. R = 0.727, SE 0.119,
    BAR = 0.960. So v3 replaces v2's MEDIUM only if Stake's v3 quote is, at
    the median of at least 15 paired games, more than 0.960 of its v2
    quote - shortened by under about 4%.
    Report-only: 2014-2019 R 0.762 (SE 0.177), 2020-2025 R 0.696 (SE
    0.161). LARGE changed through the use cap in 51 games. SMALL changed in
    1 game: nfl_sgp3's docstring says the dropped fallback fired in none of
    1,016 replayed SMALL tickets (the approved spec's count); this replay
    found it fired once in 3,295 games, so the tidy is not quite free -
    that game gets no SMALL under v3. The docstring keeps its words; this
    note corrects them. The measured SE (0.119) came in under the dry
    run's prediction (0.163), as the plan expected from the shared legs.

    python nfl/engine/experiments/sgp3_medium_test.py --dry-run
    python nfl/engine/experiments/sgp3_medium_test.py --register
    python nfl/engine/experiments/sgp3_medium_test.py --replay
    python nfl/engine/experiments/sgp3_medium_test.py --decide FILE
"""
import argparse
import hashlib
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
for _p in (ENGINE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import nfl_sgp as sgp          # noqa: E402
import nfl_sgp2 as sgp2        # noqa: E402
import nfl_sgp3 as sgp3        # noqa: E402

PLAN_FILE = HERE / "sgp3_medium_test_plan.sha256"
REPLAY_OUT = HERE / "sgp3_medium_replay.json"
OUT = HERE / "sgp3_medium_test.json"
LOG = ENGINE.parent / "data" / "prediction_history.json"
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
RULES = {"nfl_sgp3": ENGINE / "nfl_sgp3.py", "nfl_sgp2": ENGINE / "nfl_sgp2.py", "nfl_sgp": ENGINE / "nfl_sgp.py"}
SEASONS = (2014, 2025)
PERIODS = {"2014-2019": (2014, 2019), "2020-2025": (2020, 2025)}
Z = 1.96
POWER_Z = 0.841621
MIN_PAIRS = 15
DECIDED = (sgp.WON, sgp.LOST)


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def rule_hashes():
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in RULES.items()}


def check_plan(path=PLAN_FILE, register=False, rules=False):
    """The registration; with `rules`, also that the rule code is as
    registered (the replay step - the decision step reads quotes only)."""
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        moved = [k for k, v in stored["rules"].items() if rule_hashes().get(k) != v] if rules else []
        if moved:
            raise SystemExit(f"rule code moved since registration: {moved}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "rules": rule_hashes(),
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of sgp3_medium_test plan_text() and of the rule code, written before any v3 ticket "
                      "was replayed or any v3 quote typed; --replay refuses if either moves, --decide if the plan does"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the replay

def records():
    import nfl_sgp2_backtest as b2
    import nfl_sgp_backtest as bk
    data = bk.inputs(bk.TD_PRICES)
    recs, _ = b2.records(data["games"], data["blend"], data["td_rows"], data["prices"])
    return [r for r in recs if SEASONS[0] <= r["season"] <= SEASONS[1]]


def built(recs, grade):
    """Per game: v2's and v3's four tickets (graded when `grade`)."""
    out = []
    for r in recs:
        v2 = sgp2.build_tickets(r["legs"], r["pick"], r["p_pick"])
        v3 = sgp3.build_tickets(r["legs"], r["pick"], r["p_pick"])
        if grade:
            v2 = [sgp.grade_ticket(t, r["result"]) for t in v2]
            v3 = [sgp.grade_ticket(t, r["result"]) for t in v3]
        out.append({"game_id": r["game_id"], "season": r["season"], "v2": v2, "v3": v3})
    return out


def _kind(ts, kind):
    return next(t for t in ts if t["kind"] == kind)


def changed(games):
    """The changed games: v3's MEDIUM differs from v2's."""
    rows = []
    for g in games:
        m2, shadow = _kind(g["v2"], "medium"), sgp3.medium_shadow(g["v2"], g["v3"])
        if shadow is not None:
            rows.append({"game_id": g["game_id"], "season": g["season"], "m2": m2, "m3": shadow,
                         "change": sgp3.change(m2, shadow)})
    return rows


def predicted_se(p2, p3, n):
    r = p2 / p3
    return r * math.sqrt((1 - p2) / (n * p2) + (1 - p3) / (n * p3))


def dry_run():
    """Product chances only - no outcome read."""
    rows = [c for c in changed(built(records(), grade=False)) if c["m2"]["built"] and c["m3"]["built"]]
    p2 = statistics.fmean(c["m2"]["chance"] for c in rows)
    p3 = statistics.fmean(c["m3"]["chance"] for c in rows)
    se = predicted_se(p2, p3, len(rows))
    return {"changed_both_built": len(rows), "mean_chance_v2": p2, "mean_chance_v3": p3,
            "R_from_chances": p2 / p3, "predicted_se": se, "smallest_detectable_effect": (Z + POWER_Z) * se}


def wilson(k, n, z=Z):
    if not n:
        return None, None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def rate(ts):
    d = [t for t in ts if t["result"] in DECIDED]
    k = sum(t["result"] == sgp.WON for t in d)
    lo, hi = wilson(k, len(d))
    return {"tickets": len(d), "won": k, "hit_rate": k / len(d) if d else None, "lo": lo, "hi": hi,
            "mean_chance": statistics.fmean(t["chance"] for t in d) if d else None}


def ratio(rows):
    """R = hit_v2 / hit_v3 over the changed games where both are decided,
    its linearised SE and the BAR (R + Z SE)."""
    both = [c for c in rows if c["m2"].get("result") in DECIDED and c["m3"].get("result") in DECIDED]
    y2 = [float(c["m2"]["result"] == sgp.WON) for c in both]
    y3 = [float(c["m3"]["result"] == sgp.WON) for c in both]
    n = len(both)
    if n < 2 or not sum(y3):
        return {"games": n, "R": None, "se": None, "bar": None}
    m2, m3 = statistics.fmean(y2), statistics.fmean(y3)
    r = m2 / m3
    d = [(a - r * b) / m3 for a, b in zip(y2, y3)]
    se = statistics.stdev(d) / math.sqrt(n)
    return {"games": n, "hit_v2": m2, "hit_v3": m3, "R": r, "se": se, "bar": r + Z * se}


def shape_rates(games):
    """v2 MEDIUM's hit rate by shape (report-only)."""
    by = {}
    for g in games:
        m = _kind(g["v2"], "medium")
        if m["built"]:
            by.setdefault(sgp3.shape(m), []).append(m)
    return {k: rate(v) for k, v in sorted(by.items())}


def replay_report(games):
    rows = changed(games)
    built_rows = [c for c in rows if c["m2"]["built"] and c["m3"]["built"]]
    out = {"games": len(games),
           "medium_built": {"v2": sum(_kind(g["v2"], "medium")["built"] for g in games),
                            "v3": sum(_kind(g["v3"], "medium")["built"] for g in games)},
           "changed": len(rows), "by_change": {k: sum(c["change"] == k for c in rows)
                                               for k in ("td", "total", "both", "unbuilt", "other")},
           "unbuilt_reasons": {}, "ratio": ratio(built_rows),
           "hit": {"v2": rate([c["m2"] for c in built_rows]), "v3": rate([c["m3"] for c in built_rows])},
           "by_period": {}, "v2_medium_by_shape": shape_rates(games),
           "large_changed": sum(sgp3.keys(_kind(g["v2"], "large")) != sgp3.keys(_kind(g["v3"], "large"))
                                for g in games),
           "small_changed": sum(sgp3.keys(_kind(g["v2"], "small")) != sgp3.keys(_kind(g["v3"], "small"))
                                for g in games)}
    for c in rows:
        if not c["m3"]["built"]:
            out["unbuilt_reasons"][c["m3"]["reason"]] = out["unbuilt_reasons"].get(c["m3"]["reason"], 0) + 1
    for name, (lo, hi) in PERIODS.items():
        sub = [c for c in built_rows if lo <= c["season"] <= hi]
        out["by_period"][name] = {"ratio": ratio(sub), "v2": rate([c["m2"] for c in sub]),
                                  "v3": rate([c["m3"] for c in sub])}
    return out


# ---------------------------------------------------------------- the decision

def _decimal(e):
    try:
        d = float(e.get("decimal"))
    except (TypeError, ValueError):
        return None
    return d if d > 1 else None


def _before(e):
    try:
        return pd.Timestamp(e["typed"]) < pd.Timestamp(e["kickoff"])
    except (KeyError, TypeError, ValueError):
        return False


def pairs(entries):
    """The plan's pairs from the journal: {game_id: (v2 decimal, v3 decimal)}."""
    by_id = {e.get("id"): e for e in entries if e.get("id")}
    out = {}
    for e in sorted(entries, key=lambda e: str(e.get("typed") or "")):
        if e.get("version") != sgp3.VERSION or e.get("kind") != "medium":
            continue
        e2 = by_id.get(e.get("pair"))
        if e2 is None or e2.get("kind") != "medium" or e2.get("game_id") != e.get("game_id"):
            continue
        q2, q3 = _decimal(e2), _decimal(e)
        if q2 is None or q3 is None or not (_before(e) and _before(e2)):
            continue
        out[e["game_id"]] = (q2, q3)          # the last typed pair of a game
    return out


def live_report(path=LOG):
    """The logged v3 shadows' grades, 2026 on (report-only)."""
    if not Path(path).exists():
        return None
    log = json.loads(Path(path).read_text())
    rows = []
    for p in log.get("picks", {}).values():
        for t in p.get("tickets") or []:
            s = t.get("shadow_v3")
            if t.get("kind") == "medium" and s and s.get("built"):
                rows.append({"m2": t, "m3": s})
    return {"shadows": len(rows), "v2": rate([r["m2"] for r in rows if r["m2"].get("result")]),
            "v3": rate([r["m3"] for r in rows if r["m3"].get("result")])}


def decide(entries, replay):
    got = pairs(entries)
    if len(got) < MIN_PAIRS:
        raise SystemExit(f"{len(got)} of {MIN_PAIRS} paired quotes: the decision waits")
    ratios = [q3 / q2 for q2, q3 in got.values()]
    med, bar = statistics.median(ratios), replay["ratio"]["bar"]
    return {"pairs": len(got), "median_ratio": med, "bar": bar, "ratios": sorted(ratios),
            "verdict": {"v3_replaces_medium": med > bar}, "live_report_only": live_report()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--register", action="store_true")
    g.add_argument("--replay", action="store_true")
    g.add_argument("--decide", metavar="FILE")
    a = ap.parse_args(argv)
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1))
        return
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if a.replay:
        stored = check_plan(rules=True)
        if REPLAY_OUT.exists():
            raise SystemExit(f"{REPLAY_OUT.name} exists: the replay runs once")
        res = replay_report(built(records(), grade=True))
        REPLAY_OUT.write_text(json.dumps({"generated": now, "z": Z, **res, "plan_sha256": stored["sha256"],
                                          "plan_registered_at": stored["registered_at"], "rules": stored["rules"],
                                          "plan": plan_text()}, indent=1, default=float) + "\n")
        print(json.dumps({k: res[k] for k in ("changed", "by_change", "ratio")}, default=float))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: the decision runs once")
    res = decide(json.loads(Path(a.decide).read_text()), json.loads(REPLAY_OUT.read_text()))
    OUT.write_text(json.dumps({"generated": now, **res, "plan_sha256": stored["sha256"],
                               "plan_registered_at": stored["registered_at"], "plan": plan_text()},
                              indent=1, default=float) + "\n")
    print(json.dumps(res["verdict"]))


if __name__ == "__main__":
    main()
