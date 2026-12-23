"""True medians for the yards projections: a walk-forward monotone map
(B1-11). Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
over-share or error of a mapped projection.

  The question. The yards models' big projections run high: the shipped
  report (performance.json) has receivers projected 80+ going over 40-42%
  of the time, 60-80 about 46-47%, and passers projected 275+ 43% in
  2020-25. A projection the app calls a middle number should be beaten half
  the time. A single straight-line shrink was tried and failed; this bias
  is not a straight line. Does a monotone map from "what we projected" to
  "the middle outcome of projections like this", fitted only on earlier
  seasons, fix the numbers the app shows without costing accuracy?

  What was seen before. Only the shipped report's over-shares quoted above.
  Nothing below was tuned.

  The map, one per stat (receiving, rushing, passing), for season S. Its
  data: the shipped model's walk-forward projection and the outcome of
  every labelled row the stat is measured on (nfl_props.measured), seasons
  2014 to S - 1. Cut those projections at their 5%, 10%, ..., 95% quantiles
  into 20 bins; in each, take the median projection and the median outcome;
  fit an increasing isotonic regression of the median outcomes on the median
  projections, weighted by the bin's rows (sklearn IsotonicRegression; equal
  median projections are merged first, their outcomes averaged by rows).
  The mapped projection is the straight-line interpolation between those
  points; beyond the first or last point it is the projection moved by that
  end point's gap (slope 1), and never below 0. The map keeps the order of
  any two players (it can tie them, never swap them). It is applied to every
  projection of the stat. The first mapped season is 2016 (two seasons of
  out-of-sample projections behind it).

  The baseline is the shipped model (nfl_props' ridge per stat, on
  ridge_columns(stat): what is shipped at registration, including B1-06's
  and B1-09's columns), refitted walk-forward; it must equal nfl_props'
  walk-forward on every row to 1e-6, or nothing is scored. The mapped
  projection is the map applied to it.

  The rows. Labelled rows the stat is measured on, seasons 2016-2026,
  kickoff before 2026-12-23T00:00Z. "Shown" rows, what the app reads: for
  receiving and rushing each team-game's three measured players with the
  highest baseline projection (ties by gsis id); for passing every measured
  row (the starting quarterback). "Over" is outcome > projection, as
  nfl_props.report counts it.

  The rule (the approver's, B1-11), for each stat on its own; the map ships
  for a stat only if ALL of
    (i)   on the shown rows, the over-share with the map is strictly closer
          to 50% than the baseline's, in 2016-2019 AND in 2020-2025;
    (ii)  on all its rows, pooled 2016-2026, the mean of |mapped - outcome|
          - |baseline - outcome| plus 1.96 x its game-clustered SE is below
          +0.05 yards (the error is not worse by more than 0.05 yards);
    (iii) in every nfl_props.BIN_EDGES bin of the baseline projection above
          the lowest (which the 0-yard games pin), with at least 300 rows
          pooled 2016-2026, the over-share with the map is no further from
          50% than the baseline's.
  Three stats, three separate decisions; the rule is the approver's and is
  not a significance test of the over-share, so it is not corrected for the
  three. A stat that passes ships its map in a separate change, fitted on
  every earlier season's out-of-sample projections as here.

  The future guard (registered now, run later). After the 2027 regular
  season, a check reruns the walk-forward with and without each shipped map
  on the games from 2026-12-23 through the 2027 season; if the shown rows'
  over-share with the map is further from 50% than without it, that map is
  withdrawn and the record says so.

  Secondary, reported and never a reason to ship: each period's and 2026's
  over-shares and errors, each season's, the leaders (top one per
  team-game), the by-bin table for both, by position.

  Smallest detectable effect (G1-03: from --dry-run, no judged outcome of
  the scored rows):
    receiving: shown rows 6,408 (2016-19) and 10,154 (2020-25); an
      over-share's SE there is 0.62 and 0.50 points, so (i) cannot tell
      a move under about 2.4 points from noise. (ii)'s predicted SE is
      0.0092 yards (45,376 rows in 2,985 games): with 80% power
      the guard passes only if the error changes by less than +0.024 yards.
    rushing: shown rows 6,240 (2016-19) and 9,915 (2020-25); an
      over-share's SE there is 0.63 and 0.50 points, so (i) cannot tell
      a move under about 2.5 points from noise. (ii)'s predicted SE is
      0.0120 yards (21,564 rows in 2,985 games): with 80% power
      the guard passes only if the error changes by less than +0.016 yards.
    passing: shown rows 2,136 (2016-19) and 3,386 (2020-25); an
      over-share's SE there is 1.08 and 0.86 points, so (i) cannot tell
      a move under about 4.2 points from noise. (ii)'s predicted SE is
      0.0677 yards (5,970 rows in 2,985 games): with 80% power
      the guard passes only if the error changes by less than -0.140 yards.
    For passing that means the error must fall by about 0.14 yards: the
    guard is likely to stop the passing map even if it does no harm. That
    is the approver's margin and is kept; a passing fail on (ii) alone is
    not evidence the map hurts.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in median_map_test_plan.sha256 and main() refuses to
run if it moves.

  * Registered ccb485c, 2026-12-23 (sha256 11656af46d7e...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (median_map_test.json). The three baselines
    equalled the shipped models on every row (gap 0.0).
  * ONE OF THREE PASSES:
      receiving  top-3 over-share 51.8% -> 50.3% (2016-19), 51.9% -> 50.3%
                 (2020-25), 53.0% -> 50.9% (2026); MAE -0.057 yards (guard
                 -0.039 < +0.05); no judged bin further from 50% (80+:
                 40.5% -> 44.0%). PASS: the map ships for receiving.
      rushing    top-3 over-share 51.9% -> 50.5% and 53.2% -> 51.4%; MAE
                 -0.058 yards (guard -0.036); but the 80+ bin (398 rows)
                 went 47.7% -> 47.2%, further from 50%. FAIL on (iii).
      passing    over-share 49.7% -> 49.8% and 48.6% -> 48.6% (not closer
                 in 2020-25); MAE +0.066 (guard +0.20); the 200-225 bin
                 50.0% -> 50.5%. FAIL.
    VERDICT: receiving ships in a separate change.
  * Seen in the run: at registration the shown rows' projections ran LOW
    (over 52-53%), not high as performance.json's bins had read; the 80+
    receiving bin is still high (40.5% over) and the map moves it to 44.0%.
    The future guard stands for the receiving map.

    python nfl/engine/experiments/median_map_test.py [--dry-run | --register]
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nfl_backtest as bt  # noqa: E402
import nfl_data as nd      # noqa: E402
import nfl_props as npr    # noqa: E402
import props_design as pd_  # noqa: E402

PLAN_FILE = Path(__file__).with_name("median_map_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
STATS = ("rec", "rush", "pass")
BINS = 20
FIRST = 2016
SPAN = (2014, 2026)
PERIODS = {"2016-2019": (2016, 2019), "2020-2025": (2020, 2025)}
MARGIN = 0.05
Z_GUARD = 1.96
MIN_BIN_ROWS = 300
TOP = 3
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES,
          "approach": nd.DATA / "approach.csv.gz", "approach_players": nd.DATA / "approach_players.csv.gz",
          "props_design": pd_.HERE}


# ---------------------------------------------------------------- the map

class MedianMap:
    """The plan's monotone map from a projection to the median outcome."""

    def fit(self, proj, actual, bins=BINS):
        proj, actual = np.asarray(proj, float), np.asarray(actual, float)
        edges = np.quantile(proj, np.linspace(0, 1, bins + 1)[1:-1])
        k = np.searchsorted(edges, proj, side="right")
        xs, ys, ws = [], [], []
        for b in range(bins):
            m = k == b
            if m.any():
                xs.append(float(np.median(proj[m])))
                ys.append(float(np.median(actual[m])))
                ws.append(float(m.sum()))
        d = pd.DataFrame({"x": xs, "y": ys, "w": ws})
        d["yw"] = d["y"] * d["w"]
        d = d.groupby("x", sort=True)[["yw", "w"]].sum()
        x = d.index.to_numpy(float)
        y = (d["yw"] / d["w"]).to_numpy(float)
        self.x = x
        self.y = IsotonicRegression(increasing=True).fit(x, y, sample_weight=d["w"].to_numpy(float)).predict(x)
        return self

    def predict(self, proj):
        p = np.asarray(proj, float)
        out = np.interp(p, self.x, self.y)
        lo, hi = p < self.x[0], p > self.x[-1]
        out[lo] = p[lo] + (self.y[0] - self.x[0])
        out[hi] = p[hi] + (self.y[-1] - self.x[-1])
        return np.where(np.isfinite(p), np.maximum(out, 0.0), np.nan)

    def points(self):
        return [[round(float(a), 3), round(float(b), 3)] for a, b in zip(self.x, self.y)]


def measured_rows(pf, stat, pb):
    return (npr.labelled(pf) & npr.measured(pf, stat) & pb.notna()).to_numpy()


def mapped(pf, stat, pb, first=FIRST, last=SPAN[1]):
    """The walk-forward mapped projection (NaN before `first`) and each
    season's map points."""
    y = pf[npr.YARDS[stat]].to_numpy(float)
    b = pb.to_numpy(float)
    season = pf["season"].to_numpy()
    rows = measured_rows(pf, stat, pb)
    out = np.full(len(pf), np.nan)
    maps = {}
    for s in range(first, last + 1):
        train = rows & (season >= SPAN[0]) & (season <= s - 1)
        test = (season == s) & np.isfinite(b)
        if not train.any() or not test.any():
            continue
        m = MedianMap().fit(b[train], y[train])
        out[test] = m.predict(b[test])
        maps[s] = m.points()
    return pd.Series(out, index=pf.index), maps


def shown(pf, stat, sel, pb):
    """The plan's shown rows within `sel`: each team-game's top three by
    baseline projection (rushing, receiving), every row (passing)."""
    if stat == "pass":
        return sel.copy()
    d = pd.DataFrame({"g": pf["game_id"].to_numpy()[sel], "t": pf["team"].to_numpy()[sel],
                      "id": pf["gsis_id"].to_numpy()[sel], "p": pb.to_numpy(float)[sel]},
                     index=np.flatnonzero(sel))
    d = d.sort_values(["g", "t", "p", "id"], ascending=[True, True, False, True], kind="mergesort")
    top = d.groupby(["g", "t"]).head(TOP).index.to_numpy()
    out = np.zeros(len(pf), bool)
    out[top] = True
    return out


def leaders(pf, sel, pb):
    d = pd.DataFrame({"g": pf["game_id"].to_numpy()[sel], "t": pf["team"].to_numpy()[sel],
                      "id": pf["gsis_id"].to_numpy()[sel], "p": pb.to_numpy(float)[sel]},
                     index=np.flatnonzero(sel))
    d = d.sort_values(["g", "t", "p", "id"], ascending=[True, True, False, True], kind="mergesort")
    out = np.zeros(len(pf), bool)
    out[d.groupby(["g", "t"]).head(1).index.to_numpy()] = True
    return out


# ---------------------------------------------------------------- the run

def build():
    games, lines, frame, state = pd_.load_core()
    pf = npr.build(games, npr.load_lines(), listed=state["listed"], last=state["last_table"])
    return games, pf


def scored_rows(pf, stat, pb, pc):
    kick = pd.to_datetime(pf["kickoff"], utc=True, errors="coerce")
    return (measured_rows(pf, stat, pb) & pc.notna().to_numpy() & (pf["season"] >= FIRST).to_numpy()
            & (pf["season"] <= SPAN[1]).to_numpy() & (kick < CUT).to_numpy())


def _over(y, p, m):
    return {"rows": int(m.sum()), "over": float((y[m] > p[m]).mean()) if m.any() else None}


def judge_stat(pf, stat, pb, pc):
    y = pf[npr.YARDS[stat]].to_numpy(float)
    b, c = pb.to_numpy(float), pc.to_numpy(float)
    season = pf["season"].to_numpy()
    gid = pf["game_id"].to_numpy()
    sel = scored_rows(pf, stat, pb, pc)
    sh = shown(pf, stat, sel, pb)
    lead = leaders(pf, sel, pb)
    out = {"periods": {}, "seasons": {}}
    closer = []
    for name, (lo, hi) in {**PERIODS, "2026": (2026, 2026)}.items():
        m = sh & (season >= lo) & (season <= hi)
        ob, oc = _over(y, b, m), _over(y, c, m)
        dist_b = abs(ob["over"] - 0.5) if ob["over"] is not None else None
        dist_c = abs(oc["over"] - 0.5) if oc["over"] is not None else None
        a = sel & (season >= lo) & (season <= hi)
        out["periods"][name] = {"shown_rows": ob["rows"], "over_base": ob["over"], "over_mapped": oc["over"],
                                "closer": None if dist_b is None else bool(dist_c < dist_b),
                                "mae_base": float(np.abs(b[a] - y[a]).mean()) if a.any() else None,
                                "mae_mapped": float(np.abs(c[a] - y[a]).mean()) if a.any() else None,
                                "leaders_over_base": _over(y, b, lead & a)["over"],
                                "leaders_over_mapped": _over(y, c, lead & a)["over"]}
        if name in PERIODS:
            closer.append(out["periods"][name]["closer"])
    for s in range(FIRST, SPAN[1] + 1):
        m = sh & (season == s)
        if m.any():
            out["seasons"][s] = {"over_base": float((y[m] > b[m]).mean()), "over_mapped": float((y[m] > c[m]).mean())}
    d = np.abs(c[sel] - y[sel]) - np.abs(b[sel] - y[sel])
    pooled = bt.paired_diff(d, gid[sel])
    guard = pooled["diff"] + Z_GUARD * pooled["se_game"]
    bins, worse = [], []
    edges = npr.BIN_EDGES[stat]
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = sel & (b >= lo) & (b < hi)
        row = {"lo": lo, "hi": None if hi == math.inf else hi, "rows": int(m.sum()),
               "over_base": float((y[m] > b[m]).mean()) if m.any() else None,
               "over_mapped": float((y[m] > c[m]).mean()) if m.any() else None,
               "judged": bool(i > 0 and m.sum() >= MIN_BIN_ROWS)}
        if row["judged"]:
            row["further"] = bool(abs(row["over_mapped"] - 0.5) > abs(row["over_base"] - 0.5))
            if row["further"]:
                worse.append(lo)
        bins.append(row)
    rule = {"i_closer_in_both": bool(all(c is True for c in closer)),
            "ii_guard_upper": guard, "ii_not_worse": bool(guard < MARGIN),
            "iii_bins_further": worse, "iii_ok": not worse}
    rule["pass"] = bool(rule["i_closer_in_both"] and rule["ii_not_worse"] and rule["iii_ok"])
    pos = pf["position"].to_numpy()
    out.update(pooled=pooled, rule=rule, bins=bins,
               shown_over={"base": float((y[sh] > b[sh]).mean()), "mapped": float((y[sh] > c[sh]).mean())},
               by_position={p: {"rows": int((sh & (pos == p)).sum()),
                                "over_base": float((y[sh & (pos == p)] > b[sh & (pos == p)]).mean()),
                                "over_mapped": float((y[sh & (pos == p)] > c[sh & (pos == p)]).mean())}
                            for p in npr.MEASURED_ON[stat] if (sh & (pos == p)).any()})
    return out


def run(dry=False):
    t0 = time.time()
    games, pf = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT),
           "checks": {}, "maps": {}}
    proj = {}
    for stat in STATS:
        pb, chk = pd_.yards_baseline(pf, stat, SPAN)
        out["checks"][stat] = chk
        pc, maps = mapped(pf, stat, pb)
        proj[stat] = (pb, pc)
        out["maps"][stat] = maps
    if dry:
        kinds = {"rush": "NFL rushing yards MAE", "rec": "NFL receiving yards MAE", "pass": "NFL passing yards MAE"}
        dr = {"checks": out["checks"]}
        season = pf["season"].to_numpy()
        for stat, (pb, pc) in proj.items():
            sel = scored_rows(pf, stat, pb, pc)
            sh = shown(pf, stat, sel, pb)
            mde = pd_.yards_dry_run(pf, stat, pb, pc, CUT, Z_GUARD, kinds[stat])
            n = {k: int((sh & (season >= lo) & (season <= hi)).sum()) for k, (lo, hi) in PERIODS.items()}
            dr[stat] = {"guard": mde, "shown_rows": n,
                        "over_share_se": {k: 0.5 / math.sqrt(v) if v else None for k, v in n.items()},
                        "guard_sees_harm_above": MARGIN - (Z_GUARD + pd_.POWER_Z) * mde["predicted_se"]}
        dr["seconds"] = round(time.time() - t0, 1)
        return dr
    for stat, (pb, pc) in proj.items():
        if not out["checks"][stat]["ok"]:
            out[stat] = {"scored": False}
            continue
        out[stat] = judge_stat(pf, stat, pb, pc)
        out[stat]["scored"] = True
    out["verdict"] = {"ship": [s for s in STATS if out[s].get("scored") and out[s]["rule"]["pass"]],
                      "not_scored": [s for s in STATS if not out[s].get("scored")]}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="row counts and the guard's power; no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "median_map_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "median_map_test")
    result = run()
    result.update(plan_sha256=stored["sha256"], plan_registered_at=stored["registered_at"],
                  inputs=stored["inputs"], plan=pd_.plan_text(__doc__))
    pd_.write_once(OUT, result)
    for s in STATS:
        r = result[s]
        if not r.get("scored"):
            print(f"  {s}: not scored")
            continue
        p = r["periods"]
        print(f"  {s}: shown over " + " ".join(f"{k} {v['over_base']:.3f}->{v['over_mapped']:.3f}" for k, v in p.items())
              + f"  MAE diff {r['pooled']['diff']:+.4f} (guard {r['rule']['ii_guard_upper']:+.4f})"
              + f"  bins further {r['rule']['iii_bins_further']} -> {'PASS' if r['rule']['pass'] else 'fail'}")
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
