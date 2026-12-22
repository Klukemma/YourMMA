"""Same-game tickets v2: does CONFIDENT 0.725 with TD_FLOOR 0.275 beat the
shipped 0.65 with 0.45? One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-22, before this file computed any
figure of the pair (0.725, 0.275) in any season.

  The question. The owner asked whether v2's tickets would do better with
  CONFIDENT 0.725 (a game gets tickets when the pick's blend chance is 72.5%
  or more) and TD_FLOOR 0.275 (a TD leg needs a 27.5% chance or more) than
  with the shipped CONFIDENT 0.65 and TD_FLOOR 0.45, and to keep the winner.
  CHALLENGER = (0.725, 0.275), INCUMBENT = (0.65, 0.45).

  What was seen before. The incumbent was chosen on 2014-2019 on 2026-11-24
  by nfl_sgp2's objective. On 2026-12-21 the TD model gained the red-zone
  coach and who-else-is-out features, and the grid's 2014-2019 SMALL figures
  were re-measured with it: (0.65, 0.45) built in 28.2% of games, hit 44.5%
  (201 of 452); (0.70, 0.40) 28.6%, 45.0%; (0.70, 0.45) 22.0%, 46.6%;
  (0.65, 0.40) 37.3%, 43.1%. The grid's 2020-2025 figures on the earlier TD
  model are on file (nfl/data/sgp2_backtest.json) and have been seen.
  Nothing of the challenger has been computed, in any season.

  The measure: nfl_sgp2's own objective, unchanged - SMALL's hit rate,
  won / (won + lost), among pairs that build SMALL in at least COVERAGE_MIN
  (25%) of the games. SMALL is the owner's ticket: the pick's WIN beside
  the pick's best TD scorer (nfl_sgp2.build_tickets). Ties go, as in
  nfl_sgp2_backtest.objective, to the larger coverage, then the lower
  CONFIDENT, then the lower TD_FLOOR, compared as exact fractions.

  What the measure does not credit. A lower TD_FLOOR admits less likely TD
  legs, which pay more when they land; hit rate does not count the payout,
  and no anytime-TD price history exists before 2026-11-24, so no return can
  be measured on these seasons. The market prices both chance and payout
  (nfl_sgp2.NO_EDGE). The mean chance of SMALL's tickets is reported beside
  the hit rate so the difference in what each ticket needs to land is seen.

  The rows. Exactly what the shipped replay reads: nfl_sgp2_backtest's
  bk.inputs() (walk-forward blend, walk-forward TD chances of the shipped
  TD model, its shipped usage groups) and records() - every final game from
  2014 with its box score on file. The data files are hashed at
  registration and the run refuses if any has moved.

  The decision, on 2014-2025 pooled (every season before the current one).
  Neither pair is the 2014-2019 choice of the shipped TD model, so 2014-2019
  is no longer the choosing period for either, and the pooled seasons use
  all the data before the current season. A pair is eligible when it builds
  SMALL in at least 25% of the pooled games. The winner is the eligible pair
  with the higher pooled SMALL hit rate (ties as above). If the CHALLENGER
  wins, nfl_sgp2.py ships CONFIDENT 0.725 and TD_FLOOR 0.275, with a note
  that this test chose them; otherwise the INCUMBENT stays. If neither is
  eligible, the INCUMBENT stays.

  Reported, never deciding: for each pair, per period (2014-2019,
  2020-2025, 2014-2025, and 2026 through the data on file), the games, the
  confident games, and per kind (SMALL, ROOKIE, MEDIUM, LARGE) the tickets,
  coverage, won, lost, void, hit rate and mean chance; SMALL by season; how
  many games both pairs ticket and how often their SMALL tickets are the
  same; and the pooled SMALL hit-rate difference (challenger - incumbent)
  with a 95% interval from 2,000 bootstrap resamples of the pooled games
  (numpy seed 20261222).

POST-REGISTRATION NOTES

  (none yet)
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nfl_data as nd  # noqa: E402
import nfl_sgp as sgp  # noqa: E402
import nfl_sgp2 as sgp2  # noqa: E402
import nfl_sgp2_backtest as bk2  # noqa: E402

PLAN_FILE = Path(__file__).with_name("sgp2_pair_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
CHALLENGER = (0.725, 0.275)
INCUMBENT = (0.65, 0.45)
POOLED = (2014, 2025)
SPANS = {"2014-2019": (2014, 2019), "2020-2025": (2020, 2025), "2014-2025": POOLED}
LATEST = 2026
BOOT, SEED = 2000, 20261222
INPUT_FILES = ("games.csv.gz", "player_games.csv.gz", "snaps.csv.gz", "injuries.csv.gz",
               "approach.csv.gz", "approach_players.csv.gz", "team_games.csv.gz", "qb_games.csv.gz")


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def inputs_sha256(data=nd.DATA, names=INPUT_FILES):
    return {n: hashlib.sha256((Path(data) / n).read_bytes()).hexdigest() for n in names}


def check_plan(path=PLAN_FILE):
    current, inp = plan_sha256(), inputs_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}")
        if stored["inputs_sha256"] != inp:
            moved = sorted(k for k in inp if stored["inputs_sha256"].get(k) != inp[k])
            raise SystemExit(f"data moved since registration: {moved}")
        return stored
    stored = {"sha256": current, "inputs_sha256": inp,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of sgp2_pair_test plan_text() and of the nfl/data files the replay "
                      "reads, written before the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def cells(recs, pair):
    """The pair's bk2.cell() per period (SPANS and LATEST), and its tickets."""
    built = bk2.tickets(recs, *pair)
    spans = dict(SPANS, **{str(LATEST): (LATEST, LATEST)})
    return {name: bk2.cell(bk2._in(recs, span), bk2._in(built, span), pair[0])
            for name, span in spans.items()}, built


def key(cell, pair):
    """nfl_sgp2_backtest.objective's ordering, for one pair's cell."""
    s = cell["small"]
    return (Fraction(s["won"], s["won"] + s["lost"]), Fraction(s["tickets"], cell["games"]),
            -Fraction(str(pair[0])), -Fraction(str(pair[1])))


def eligible(cell):
    return (cell["games"] > 0 and Fraction(cell["small"]["tickets"], cell["games"])
            >= Fraction(str(sgp2.COVERAGE_MIN)) and cell["small"]["won"] + cell["small"]["lost"] > 0)


def decide(pooled):
    """{pair: pooled cell} -> the winning pair (INCUMBENT if neither is eligible)."""
    ok = [p for p in (INCUMBENT, CHALLENGER) if eligible(pooled[p])]
    if not ok:
        return INCUMBENT, "neither pair builds SMALL in enough games"
    best = max(ok, key=lambda p: key(pooled[p], p))
    return best, None


def small_by_game(built, recs):
    """Per record (in order): 1 won, 0 lost, None no decided SMALL ticket."""
    out = {}
    for t in built:
        if t["kind"] == "small" and t["built"] and t["result"] in (sgp.WON, sgp.LOST):
            out[t["game_id"]] = 1 if t["result"] == sgp.WON else 0
    return [out.get(r["game_id"]) for r in recs]


def boot_diff(a, b, n=BOOT, seed=SEED):
    """95% interval of hit(b) - hit(a) over resamples of the games."""
    a = np.array([np.nan if x is None else x for x in a], dtype=float)
    b = np.array([np.nan if x is None else x for x in b], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = []
    for row in idx:
        ra, rb = a[row], b[row]
        if np.isnan(ra).all() or np.isnan(rb).all():
            continue
        diffs.append(np.nanmean(rb) - np.nanmean(ra))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"resamples": len(diffs), "lo": float(lo), "hi": float(hi)}


def overlap(built_a, built_b):
    sig = lambda t: tuple(leg["key"] for leg in t["legs"])  # noqa: E731
    a = {t["game_id"]: sig(t) for t in built_a if t["kind"] == "small" and t["built"]}
    b = {t["game_id"]: sig(t) for t in built_b if t["kind"] == "small" and t["built"]}
    both = set(a) & set(b)
    return {"incumbent_games": len(a), "challenger_games": len(b), "both": len(both),
            "same_ticket": sum(a[g] == b[g] for g in both)}


def by_season(built):
    out = {}
    for t in built:
        if t["kind"] == "small" and t["built"] and t["result"] in (sgp.WON, sgp.LOST):
            s = out.setdefault(str(t["season"]), {"won": 0, "lost": 0})
            s["won" if t["result"] == sgp.WON else "lost"] += 1
    for s in out.values():
        s["hit_rate"] = s["won"] / (s["won"] + s["lost"])
    return dict(sorted(out.items()))


def run():
    data = bk2.bk.inputs()
    recs, left_out = bk2.records(data["games"], data["blend"], data["td_rows"], data["prices"])
    figures, built = {}, {}
    for name, pair in (("incumbent", INCUMBENT), ("challenger", CHALLENGER)):
        figures[name], built[name] = cells(recs, pair)
    pooled = {INCUMBENT: figures["incumbent"]["2014-2025"], CHALLENGER: figures["challenger"]["2014-2025"]}
    winner, why = decide(pooled)
    rows = bk2._in(recs, POOLED)
    diff = boot_diff(small_by_game(built["incumbent"], rows), small_by_game(built["challenger"], rows))
    return {
        "incumbent": {"pair": list(INCUMBENT), "periods": figures["incumbent"],
                      "small_by_season": by_season(built["incumbent"])},
        "challenger": {"pair": list(CHALLENGER), "periods": figures["challenger"],
                       "small_by_season": by_season(built["challenger"])},
        "eligible": {"incumbent": eligible(pooled[INCUMBENT]), "challenger": eligible(pooled[CHALLENGER])},
        "pooled_small_hit_diff": dict(diff, point=(pooled[CHALLENGER]["small"]["hit_rate"] or 0)
                                      - (pooled[INCUMBENT]["small"]["hit_rate"] or 0),
                                      report_only=True),
        "overlap_2014_2025": overlap([t for t in built["incumbent"] if POOLED[0] <= t["season"] <= POOLED[1]],
                                     [t for t in built["challenger"] if POOLED[0] <= t["season"] <= POOLED[1]]),
        "games_left_out": len(left_out),
        "verdict": {"winner": "challenger" if winner == CHALLENGER else "incumbent", "pair": list(winner),
                    "why_incumbent_by_default": why},
    }


def main(argv=None):
    if OUT.exists():
        print(f"{OUT.name} already holds the registered run's result; nothing run.")
        return 1
    registered = check_plan()
    print(f"plan sha256 {registered['sha256'][:12]} registered {registered['registered_at']}")
    result = run()
    result.update(plan_sha256=registered["sha256"], plan_registered_at=registered["registered_at"],
                  inputs_sha256=registered["inputs_sha256"], plan=plan_text())
    if OUT.exists():
        raise SystemExit(f"{OUT.name} appeared during the run; not overwritten")
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    for name in ("incumbent", "challenger"):
        for period, c in result[name]["periods"].items():
            s = c["small"]
            print(f"  {name:10s} {period:9s} SMALL {s['tickets']:4d} of {c['games']:4d} games "
                  f"({s['coverage'] or 0:.1%}), hit {s['hit_rate'] or 0:.1%} ({s['won']}-{s['lost']}), "
                  f"mean chance {s['mean_chance'] or 0:.1%}")
    print(f"  pooled diff {result['pooled_small_hit_diff']}")
    print(f"  overlap {result['overlap_2014_2025']}")
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


def register():
    """Write the plan's sha256 and the inputs' (only when absent)."""
    if PLAN_FILE.exists():
        raise SystemExit(f"{PLAN_FILE.name} exists; the plan is already registered")
    stored = check_plan()
    print(f"registered plan sha256 {stored['sha256']} at {stored['registered_at']}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--register"]:
        register()
        raise SystemExit(0)
    raise SystemExit(main(sys.argv[1:]))
