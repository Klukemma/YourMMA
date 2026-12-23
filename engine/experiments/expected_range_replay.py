"""G1-20's proof: replayed over past seasons, does the 90% expected range
hold the count of right picks as often as it says?

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any
season's count of right picks against its range.

  The line. Each Record card gets one line: "N of M right; our chances
  expected lo-hi (90% range)", lo and hi from shared/expected_range.py's
  central_range(): the exact Poisson-binomial distribution of the number
  right, given each settled pick's chance, with at most 5% of its weight
  below lo and at most 5% above hi. If the chances are right, a season's
  count lands outside its range with the exact chance miss_rate (at most
  10%, less for discrete counts). This test replays the line over past
  seasons the apps did not log, built from the chances each app shows.

  The units. One unit is one season of one sport (one league for soccer):
    NFL     nfl_model.walk_forward's blend_prob (the chance the app shows,
            from models fitted on earlier seasons), every played game of the
            seasons 2016-2025 (nfl_backtest.CONFIRM) that did not end tied.
            The pick is the side the blend favours; its chance max(b, 1-b);
            right when that side won. 10 units.
    UFC     the shipped blend, market_blend.blend(p_model, market_blend.devig
            (closing pair)), on the closing-priced fights of
            experiments/model_compare_baseline_symmetric.csv (the shipped
            recipe's walk-forward; closing pairs matched from odds.csv as
            blend_recalibration.raw_pairs matches them), by calendar year
            2011-2026 (no 2025 closing lines are on file, and 2026 runs to
            2026-08-08). Chance max(p, 1-p); right when that corner won.
            15 units.
    soccer  soccer_model.shipped_pick (the pick the app makes, each league
            on its own measured rule) on every match on file
            (soccer_data.load_matches(leagues="all")), for the 37 leagues the
            app carries: E0 SP1 I1 D1 F1 E1 SP2 I2 D2 F2 E2 E3 EC SC0 SC1 SC2
            SC3 N1 B1 P1 T1 G1 ARG AUT BRA CHN DNK FIN IRL JPN MEX NOR POL
            ROU SWE SWZ USA - each league's confirmation seasons
            (soccer_backtest.periods_for: 2016-2025, 2019-2025 for the extra
            leagues), matches with a result and a pick (an "unpriced" match
            has none). Chance: the largest of the three; right when that
            result came. One unit per league and season.
  A unit with fewer than 20 picks is left out and counted.

  The measure, per unit: lo, hi and miss_rate from central_range(chances,
  0.90) and whether the count right fell outside [lo, hi].

  The rule. Over all N units of the three sports: O = units outside,
  E = the sum of their miss_rate, V = the sum of miss_rate x (1 -
  miss_rate). PASS if O <= E + 1.644854 x sqrt(V) (one-sided 95%): the
  share outside is no higher than the exact rate the ranges imply, plus
  sampling error. The same bound per sport is reported, and it decides
  what each app's line says: a sport whose own O is above its own bound
  gets, beside its line, "replayed over past seasons, the count fell
  outside this range more often than the range allows, so read it
  loosely" (shared/expected_range.REPLAY_MISSED); a sport within it gets
  nothing more. The line ships in every app either way: it reads the
  logged chances, moves no pick and no chance.

  What was seen before. The apps publish the NFL backtest's accuracy per
  season, the soccer leagues' accuracy per confirmation period and the UFC
  accuracy by year - the counts right are near what is judged here, seen.
  It is also known that the shipped UFC blend is underconfident
  (calibration slope 1.33, blend_recalibration), which predicts more UFC
  years above their range than the ranges allow. No range was computed on
  any of these before registration.

  Secondary, reported and never a reason to pass: per sport O, E, the
  bound and N; the units above and below their range separately; each
  unit's numbers.

  Smallest detectable effect (from --dry-run, which reads the chances and
  no outcome: each unit's miss_rate depends on its chances alone). An
  excess of outside units the rule catches 80% of the time is about
  (1.644854 + 0.841621) x sqrt(V) units:
    all     N 350 units, E 30.8, sqrt(V) 5.30: 13.2 units, 3.8% of units
    NFL     N 10, E 0.86, sqrt(V) 0.88: 2.2 units (22% of its seasons)
    UFC     N 15, E 1.34, sqrt(V) 1.10: 2.7 units (18%)
    soccer  N 325, E 28.6, sqrt(V) 5.11: 12.7 units (3.9%)
  So the pooled rule sees an excess of about 4 points over the ~9% the
  ranges imply; NFL and UFC alone see only gross misses (2 or 3 extra
  seasons out of 10 or 15), and a sport-level pass there is weak evidence.
  The kind "expected-range coverage" has no past effects
  (scripts/registered/registry.json): no yardstick to compare with.

  Inputs, pinned by shared/prereg_v1.py: nfl/data/games.csv.gz,
  team_games.csv.gz and qb_games.csv.gz; engine/data/odds.csv and the
  walk-forward cache; every season file under soccer/data/matches (the run
  also refuses if a file was added there since). One run; the result is
  never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in expected_range_replay_plan.sha256.

  2026-12-23, run once (expected_range_replay.json): PASS. 35 of 350 units
  fell outside their 90% range; the exact expected count was 30.8 and the
  bound 39.6. By sport: NFL 1 of 10 outside (2021, fewer right than the
  range; expected 0.86, bound 2.31) - within; soccer 26 of 325 (13 above,
  13 below; expected 28.6, bound 37.0) - within; UFC 8 of 15 years, all
  above the range (2011, 2012, 2013, 2017, 2020, 2022, 2023, 2024; expected
  1.34, bound 3.15) - over its bound, as the shipped blend's known
  underconfidence (slope 1.33) predicted. So, as the plan says, the UFC
  line carries REPLAY_MISSED beside its caveat (shared/expected_range.
  replay reads this file); the NFL and soccer lines carry nothing more. No
  unit had fewer than 20 picks. The pooled pass rests mostly on soccer's
  325 units; NFL's pass on 10 seasons is weak evidence, as the plan said.

    python engine/experiments/expected_range_replay.py [--dry-run | --register]
"""
import contextlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
ROOT = ENGINE.parent
for p in (ENGINE, ROOT / "shared", ROOT / "nfl" / "engine", ROOT / "soccer" / "engine"):
    sys.path.insert(0, str(p))
import expected_range as er  # noqa: E402
import prereg_v1 as pr  # noqa: E402

LEVEL = 0.90
Z = 1.644854
POWER_Z = 0.841621
MIN_PICKS = 20
SOCCER_LEAGUES = ("E0 SP1 I1 D1 F1 E1 SP2 I2 D2 F2 E2 E3 EC SC0 SC1 SC2 SC3 N1 B1 P1 T1 G1 ARG AUT BRA CHN "
                  "DNK FIN IRL JPN MEX NOR POL ROU SWE SWZ USA").split()
UFC_CACHE = "engine/experiments/model_compare_baseline_symmetric.csv"
MATCHES = ROOT / "soccer" / "data" / "matches"


def _soccer_files():
    return sorted(str(p.relative_to(ROOT)) for p in MATCHES.glob("*/*.csv.gz"))


INPUTS = {"nfl_games": "nfl/data/games.csv.gz", "nfl_team_games": "nfl/data/team_games.csv.gz",
          "nfl_qb_games": "nfl/data/qb_games.csv.gz", "ufc_odds": "engine/data/odds.csv", "ufc_cache": UFC_CACHE}
INPUTS.update({f"soccer:{f.split('matches/')[1]}": f for f in _soccer_files()})
TEST = pr.Test(__file__, __doc__, inputs=INPUTS)


# ------------------------------------------------------------------ chances

def nfl_picks():
    """[(unit, chance, right or None)] - right read only when judging."""
    import nfl_backtest as bt
    import nfl_data as nd
    import nfl_features as nf
    import nfl_model as nm
    games = nd.load_games()
    frame, _ = nf.build_with_state(games, nd.load_team_games(), nd.load_qb_games(), nm.ELO)
    frame["market_prob"] = bt.market_prob(frame)
    f = frame.join(nm.walk_forward(frame)[["blend_prob"]])
    f = f[f["season"].between(*bt.CONFIRM) & f["played"] & (f["home_score"] != f["away_score"])
          & f["blend_prob"].notna()]
    b = f["blend_prob"].to_numpy(float)
    home_won = (f["home_score"] > f["away_score"]).to_numpy()
    return pd.DataFrame({"unit": "NFL " + f["season"].astype(int).astype(str), "chance": np.maximum(b, 1 - b),
                         "right": np.where(b >= 0.5, home_won, ~home_won)})


def ufc_picks():
    import market_blend
    from experiments import blend_recalibration as br
    from experiments import model_compare as mc
    f = pd.read_csv(ROOT / UFC_CACHE, parse_dates=["date"])
    red, blue = br.raw_pairs(f, mc.load_prices(ROOT / INPUTS["ufc_odds"], columns=("odds_a", "odds_b")))
    mk = br._devig_rows(red, blue, market_blend.devig)
    p = br._blend_rows(f["p_model"].to_numpy(), mk)
    ok = np.isfinite(p)
    f, p = f[ok], p[ok]
    y = f["y"].to_numpy() == 1
    return pd.DataFrame({"unit": "UFC " + f["date"].dt.year.astype(str), "chance": np.maximum(p, 1 - p),
                         "right": np.where(p >= 0.5, y, ~y)})


@contextlib.contextmanager
def _soccer_engine():
    """soccer/engine on the path with its own `experiments` (the UFC engine
    has a package of the same name, which would win): the UFC engine's
    paths and cached `experiments` modules are set aside while soccer runs."""
    def ours(k):
        return k == "experiments" or k.startswith("experiments.")
    held_mods = {k: sys.modules.pop(k) for k in list(sys.modules) if ours(k)}
    held_path = list(sys.path)
    sys.path[:] = [str(ROOT / "soccer" / "engine"), str(ROOT / "shared")] + [
        q for q in held_path if not str(Path(q or ".").resolve()).startswith(str(ENGINE))]
    try:
        yield
    finally:
        for k in [k for k in sys.modules if ours(k)]:
            sys.modules.pop(k)
        sys.modules.update(held_mods)
        sys.path[:] = held_path


def soccer_picks():
    with _soccer_engine():
        import soccer_backtest as sbt
        import soccer_data as sd
        import soccer_model as smod
        import soccer_leagues as slg
        m = sd.load_matches(leagues="all")
        preds = smod.predict(m, leagues=slg.MODEL_LEAGUES)
        bl, _ = smod.shipped_pick(m, preds, SOCCER_LEAGUES)
        conf = np.array([sbt.periods_for(lg)[1] for lg in m["league"]])
    q = bl[["p_h", "p_d", "p_a"]].to_numpy(float)
    keep = np.isfinite(q).all(axis=1) & m["result"].isin(("H", "D", "A")).to_numpy()
    season = m["season"].to_numpy(float)
    keep &= m["league"].isin(SOCCER_LEAGUES).to_numpy() & (season >= conf[:, 0]) & (season <= conf[:, 1])
    m, q = m[keep], q[keep]
    pick = q.argmax(axis=1)
    res = m["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    return pd.DataFrame({"unit": "soccer " + m["league"] + " " + m["season"].astype(int).astype(str),
                         "chance": q.max(axis=1), "right": pick == res})


def all_picks():
    t0 = time.time()
    out = pd.concat([nfl_picks(), ufc_picks(), soccer_picks()], ignore_index=True)
    return out, round(time.time() - t0, 1)


# ------------------------------------------------------------------ the units

def units(picks, judge):
    rows, small = [], []
    for unit, g in picks.groupby("unit", sort=True):
        if len(g) < MIN_PICKS:
            small.append({"unit": unit, "picks": int(len(g))})
            continue
        lo, hi, miss = er.central_range(g["chance"].tolist(), LEVEL)
        r = {"unit": unit, "sport": unit.split()[0], "picks": int(len(g)), "lo": lo, "hi": hi,
             "miss_rate": miss, "expected": float(g["chance"].sum())}
        if judge:
            right = int(g["right"].sum())
            r.update(right=right, word=er.word(right, lo, hi))
        rows.append(r)
    return rows, small


def bound(rows, judge):
    e = sum(r["miss_rate"] for r in rows)
    v = sum(r["miss_rate"] * (1 - r["miss_rate"]) for r in rows)
    out = {"units": len(rows), "expected_outside": e, "sqrt_v": math.sqrt(v), "bound": e + Z * math.sqrt(v),
           "smallest_detectable_units": (Z + POWER_Z) * math.sqrt(v),
           "smallest_detectable_share": (Z + POWER_Z) * math.sqrt(v) / len(rows) if rows else None}
    if judge:
        out["outside"] = sum(r["word"] != "inside" for r in rows)
        out["above"] = sum(r["word"] == "more than" for r in rows)
        out["below"] = sum(r["word"] == "fewer than" for r in rows)
        out["ok"] = out["outside"] <= out["bound"]
    return out


def by_sport(rows, judge):
    return {s: bound([r for r in rows if r["sport"] == s], judge) for s in ("NFL", "UFC", "soccer")}


def dry_run(test):
    picks, secs = all_picks()
    rows, small = units(picks.drop(columns="right"), judge=False)
    return {"all": bound(rows, False), "by_sport": by_sport(rows, False), "left_out": small, "seconds": secs}


def judge(test, stored):
    registered = {k.split(":", 1)[1] for k in stored["inputs"] if k.startswith("soccer:")}
    now = {f.split("matches/")[1] for f in _soccer_files()}
    if now != registered:
        raise pr.Refused(f"soccer/data/matches holds other season files than registered: "
                         f"{sorted(now ^ registered)[:5]}")
    picks, secs = all_picks()
    rows, small = units(picks, judge=True)
    pooled = bound(rows, True)
    sports = by_sport(rows, True)
    rule = ("PASS if the units outside their 90% range number no more than the exact expected count plus "
            "1.644854 x its standard deviation, over every unit of the three sports")
    v = pr.verdict(pooled["ok"], rule, {k: pooled[k] for k in ("units", "outside", "expected_outside", "bound")})
    return v, {"by_sport": sports, "all": pooled, "units": rows, "left_out": small, "seconds": secs,
               "level": LEVEL}


if __name__ == "__main__":
    sys.exit(TEST.main(sys.argv[1:], run=judge, dry_run=dry_run))
