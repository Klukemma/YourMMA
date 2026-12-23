"""A measured 50% range for each yards projection (B1-12). Pre-registered,
run once. It decides whether the range may be shown; it changes no
projection.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
coverage of a range.

  The question. A bettor faces a line, not a projection. Beside "proj. 64"
  the app could show the range half of such games fell in ("50% range
  40-90, est."), so a 6-yard gap from a line is seen inside the normal
  spread. A range is shown only if it is measured to hold half the games.

  What was seen before. Nothing measured here. Nothing below was tuned.

  The range, per stat (receiving, rushing, passing), for season S. The
  projection is the one the app shows: nfl_props' walk-forward of MODEL
  (ridge), and for receiving that through the median map (nfl_median_map,
  B1-11: walk_forward's "rec_median"). Its residual on the root scale is
  r = sqrt(outcome) - sqrt(projection). From every labelled row the stat is
  measured on (nfl_props.measured) in seasons 2014 to S - 1 with a shown
  projection, take the 25th and 75th percentiles of r in the row's cell:
  its position (nfl_props.MEASURED_ON) x its projection bin
  (nfl_props.BIN_EDGES); a cell with under 100 such rows reads its bin over
  every position, and a bin with under 100 reads the stat's whole set. The
  range is [max(0, sqrt(p) + q25)^2, (sqrt(p) + q75)^2] for projection p.
  An outcome is inside when lo <= outcome <= hi.

  The rows. Labelled rows the stat is measured on with a shown projection,
  seasons 2017-2026, kickoff before 2026-12-23T00:00Z. Periods 2017-2019
  and 2020-2025 (the approver wrote 2014-2019; receiving's median map
  starts in 2016, so its first range with an earlier season of shown
  projections is 2017, and the three stats are scored on the same seasons).

  The rule (the approver's, B1-12), for each stat on its own: the range may
  be shown for the stat only if, in 2017-2019 AND in 2020-2025 separately,
  in EVERY position x projection-bin cell with at least 300 rows in that
  period, the share of outcomes inside is within 50% +- 3 points. Three
  stats, three decisions; the rule is a calibration check, not a
  significance test, and is not corrected for the three. If a stat passes,
  the weekly run stores each player's range beside his projection (fields
  added; none changed) and the app shows it only in the player's expanded
  view, marked "est."; no chance of going over a line is computed or shown.

  Secondary, reported and never a reason to show: 2026's cells, the pooled
  coverage per stat and period, the share below lo and above hi.

  Smallest detectable effect (G1-03, from --dry-run: row counts only, no
  judged outcome). The rule has no test statistic; its power is the chance
  that a range that holds exactly 50% in every cell still lands within
  +-3 points in every judged cell, by the binomial on each cell's rows:
    receiving: 34 judged cells (smallest 311 rows); a range
      that holds exactly 50% everywhere passes with chance 0.03.
    rushing: 21 judged cells (smallest 344 rows); a range
      that holds exactly 50% everywhere passes with chance 0.05.
    passing: 7 judged cells (smallest 319 rows); a range
      that holds exactly 50% everywhere passes with chance 0.26.
    So the rule as approved is far stricter than its words suggest: at 300
    rows a cell's share has an SE of 2.9 points, and with 7 to 34 cells a
    true 50% range fails somewhere most of the time. It is kept as the
    approver wrote it; a fail is NOT evidence the range is wrong, and a
    rule with room for noise would be the owner's call.

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in band_test_plan.sha256 and main() refuses to run
if it moves.

  * Registered 0f1a38c, 2026-12-23 (sha256 dafef6ed80bc...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (band_test.json). NO STAT PASSES; no range
    is shown.
      receiving  inside 49.8% (2017-19) and 51.5% (2020-25) overall, but 5
                 cells outside 47-53%, all 2020-25 and all too wide: WR 5-10
                 yards 56.5% (1,332 rows), WR 0-5 54.7%, TE 30-45 53.8%,
                 TE 5-10 53.3%, RB 0-5 53.1%.
      rushing    48.3% and 48.7% overall; 7 cells out, the largest the
                 quarterbacks projected 0-5 yards (40.9% and 38.7%, 778 and
                 1,538 rows) and RB 60+ in 2017-19 (44.5%).
      passing    48.1% and 49.4%; 1 cell out (225-250 in 2017-19, 45.6%,
                 478 rows).
  * Some failures are larger than the noise the plan warned of (QB rushing
    0-5, WR receiving 5-10 on over 1,300 rows): the zero-yard games and the
    small-projection cells are not well described by a root-scale residual.
    The record ships; the app shows no range. A version with its own
    handling of the 0-yard games would be a new test.

    python nfl/engine/experiments/band_test.py [--dry-run | --register]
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
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nfl_data as nd      # noqa: E402
import nfl_props as npr    # noqa: E402
import props_design as pd_  # noqa: E402

PLAN_FILE = Path(__file__).with_name("band_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
STATS = ("rec", "rush", "pass")
FROM = 2014
FIRST = 2017
LAST = 2026
PERIODS = {"2017-2019": (2017, 2019), "2020-2025": (2020, 2025)}
MIN_CELL = 300
MIN_FIT = 100
TOL = 0.03
INPUTS = {"games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
          "player_ids": nd.PLAYER_IDS, "injuries": nd.INJURIES,
          "approach": nd.DATA / "approach.csv.gz", "approach_players": nd.DATA / "approach_players.csv.gz",
          "props_design": pd_.HERE}


# ---------------------------------------------------------------- the range

def bins(proj, stat):
    edges = np.asarray(npr.BIN_EDGES[stat][1:-1], float)
    return np.searchsorted(edges, np.asarray(proj, float), side="right")


class Band:
    """The plan's quartiles of the root-scale residual by position x bin."""

    def fit(self, proj, actual, pos, stat):
        r = np.sqrt(np.maximum(actual, 0)) - np.sqrt(np.maximum(proj, 0))
        b = bins(proj, stat)
        self.stat = stat
        self.all = (float(np.quantile(r, 0.25)), float(np.quantile(r, 0.75)))
        self.by_bin, self.by_cell = {}, {}
        for k in np.unique(b):
            m = b == k
            if m.sum() >= MIN_FIT:
                self.by_bin[int(k)] = (float(np.quantile(r[m], 0.25)), float(np.quantile(r[m], 0.75)))
            for q in np.unique(pos[m]):
                mq = m & (pos == q)
                if mq.sum() >= MIN_FIT:
                    self.by_cell[(str(q), int(k))] = (float(np.quantile(r[mq], 0.25)),
                                                      float(np.quantile(r[mq], 0.75)))
        return self

    def quartiles(self, proj, pos):
        b = bins(proj, self.stat)
        return np.array([self.by_cell.get((str(q), int(k)), self.by_bin.get(int(k), self.all))
                         for q, k in zip(pos, b)], float).reshape(-1, 2)

    def range(self, proj, pos):
        p = np.sqrt(np.maximum(np.asarray(proj, float), 0))
        q = self.quartiles(proj, pos)
        return np.maximum(p + q[:, 0], 0) ** 2, np.maximum(p + q[:, 1], 0) ** 2


def shown_projection(preds, stat):
    return preds[f"{stat}_median"] if f"{stat}_median" in preds else preds[stat]


def walk(pf, stat, proj):
    """Each row's range from the band fitted on seasons FROM to S - 1."""
    y = pf[npr.YARDS[stat]].to_numpy(float)
    p = proj.to_numpy(float)
    pos = pf["position"].to_numpy()
    s = pf["season"].to_numpy()
    rows = (npr.labelled(pf) & npr.measured(pf, stat)).to_numpy() & np.isfinite(p)
    lo = np.full(len(pf), np.nan)
    hi = np.full(len(pf), np.nan)
    for season in range(FIRST, LAST + 1):
        train = rows & (s >= FROM) & (s <= season - 1)
        test = (s == season) & np.isfinite(p)
        if not train.any() or not test.any():
            continue
        band = Band().fit(p[train], y[train], pos[train], stat)
        lo[test], hi[test] = band.range(p[test], pos[test])
    return lo, hi


# ---------------------------------------------------------------- the run

def build():
    games, lines, frame, state = pd_.load_core()
    pf = npr.build(games, npr.load_lines(), listed=state["listed"], last=state["last_table"])
    preds = npr.walk_forward(pf, start=FROM, kinds=tuple(dict.fromkeys(npr.MODEL.values())))
    return pf, preds


def scored(pf, stat, proj, lo):
    kick = pd.to_datetime(pf["kickoff"], utc=True, errors="coerce")
    return ((npr.labelled(pf) & npr.measured(pf, stat)).to_numpy() & np.isfinite(proj.to_numpy(float))
            & np.isfinite(lo) & (pf["season"] >= FIRST).to_numpy() & (kick < CUT).to_numpy())


def cells(pf, stat, proj, sel):
    pos = pf["position"].to_numpy()
    b = bins(proj.to_numpy(float), stat)
    return pos, b


def judge(pf, stat, proj, lo, hi):
    y = pf[npr.YARDS[stat]].to_numpy(float)
    s = pf["season"].to_numpy()
    sel = scored(pf, stat, proj, lo)
    pos, b = cells(pf, stat, proj, sel)
    inside = (y >= lo) & (y <= hi)
    edges = npr.BIN_EDGES[stat]
    out = {"periods": {}}
    ok = True
    for name, (a, z) in {**PERIODS, "2026": (2026, 2026)}.items():
        m = sel & (s >= a) & (s <= z)
        per = {"rows": int(m.sum()), "inside": float(inside[m].mean()) if m.any() else None,
               "below": float((y[m] < lo[m]).mean()) if m.any() else None,
               "above": float((y[m] > hi[m]).mean()) if m.any() else None, "cells": []}
        for q in npr.MEASURED_ON[stat]:
            for k in range(len(edges) - 1):
                c = m & (pos == q) & (b == k)
                if not c.any():
                    continue
                share = float(inside[c].mean())
                judged = bool(name in PERIODS and c.sum() >= MIN_CELL)
                row = {"position": q, "lo": edges[k], "hi": None if edges[k + 1] == math.inf else edges[k + 1],
                       "rows": int(c.sum()), "inside": share, "judged": judged}
                if judged:
                    row["within"] = bool(abs(share - 0.5) <= TOL + 1e-12)
                    ok = ok and row["within"]
                per["cells"].append(row)
        out["periods"][name] = per
    out["failed_cells"] = [dict(c, period=k) for k, v in out["periods"].items() for c in v["cells"]
                           if c.get("judged") and not c.get("within")]
    out["pass"] = bool(ok and all(any(c.get("judged") for c in out["periods"][k]["cells"]) for k in PERIODS))
    return out


def power(pf, stat, proj, lo):
    """The chance a range that holds exactly 50% everywhere passes, from the
    judged cells' row counts (no outcome read)."""
    s = pf["season"].to_numpy()
    sel = scored(pf, stat, proj, lo)
    pos, b = cells(pf, stat, proj, sel)
    chance, sizes = 1.0, []
    for name, (a, z) in PERIODS.items():
        m = sel & (s >= a) & (s <= z)
        for q in npr.MEASURED_ON[stat]:
            for k in range(len(npr.BIN_EDGES[stat]) - 1):
                n = int((m & (pos == q) & (b == k)).sum())
                if n >= MIN_CELL:
                    lo_k, hi_k = math.ceil((0.5 - TOL) * n - 1e-9), math.floor((0.5 + TOL) * n + 1e-9)
                    chance *= float(binom.cdf(hi_k, n, 0.5) - binom.cdf(lo_k - 1, n, 0.5))
                    sizes.append(n)
    return {"judged_cells": len(sizes), "smallest": min(sizes) if sizes else None,
            "chance_a_true_50_band_passes": chance}


def run(dry=False):
    t0 = time.time()
    pf, preds = build()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT)}
    for stat in STATS:
        proj = shown_projection(preds, stat)
        lo, hi = walk(pf, stat, proj)
        out[stat] = power(pf, stat, proj, lo) if dry else judge(pf, stat, proj, lo, hi)
    if not dry:
        out["verdict"] = {"show": [s for s in STATS if out[s]["pass"]]}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="row counts and the rule's power; no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "band_test", register=True), indent=1))
        return 0
    if a.dry_run:
        print(json.dumps(run(dry=True), indent=1, default=float))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = pd_.check_plan(PLAN_FILE, __doc__, INPUTS, "band_test")
    result = run()
    result.update(plan_sha256=stored["sha256"], plan_registered_at=stored["registered_at"],
                  inputs=stored["inputs"], plan=pd_.plan_text(__doc__))
    pd_.write_once(OUT, result)
    for s in STATS:
        r = result[s]
        print(f"  {s}: " + " ".join(f"{k} inside {v['inside']:.3f} ({v['rows']})" for k, v in r["periods"].items()
                                    if v["inside"] is not None)
              + f"  failed cells {len(r['failed_cells'])} -> {'SHOW' if r['pass'] else 'not shown'}")
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
