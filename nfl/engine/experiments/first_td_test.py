"""Which side scores a game's first touchdown. The owner asked: "for both
soccer and nfl i want likeliest side for the first goal/touchdown". This is
the NFL half. Pre-registered, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed any log
loss, any fitted coefficient, or any relation between a line or a model's
number and the first touchdown.

  The question. Before kickoff, which side is likelier to score the game's
  first touchdown, and how likely is it? The app would show it on each game
  card ("First TD: KC 58%") only if a chance computed from what was known
  before kickoff beats a constant home share, walk-forward.

  What was seen before. Building nfl/data/first_td.csv.gz
  (nfl_first_td.py) counted, over all 7,497 games of 1999 through 2026 week
  15 at once, the side that scored first: home 4,184, away 3,266, no
  touchdown 47. That count was read to check the extraction: every game's
  first touchdown agreed with the first six-point jump in its running
  score. Nothing else was looked at: no arm, no line or model number set
  against the outcome, no season's split. Nothing below was tuned.

  The outcome. first_td_side in nfl/data/first_td.csv.gz: "home", "away"
  or none. Any touchdown counts (offence, defence or special teams), as a
  "first team to score a touchdown" bet is settled.

  The arms (THE MODEL in nfl_first_td.py; fitted by nfl_first_td.fit):
    A  constant: P(no TD) and the home share of first touchdowns, from the
       training games. The baseline.
    M  the market: kind "points" on the closing total_line and spread_line
       in games.csv (nflverse; spread_line is the home side's expected
       margin). Implied home and away points; P(no TD) = exp(-k T);
       P(home first | a TD) logistic in log(home points / away points).
    O  our own model: the same form on nfl_model.walk_forward's total_pred
       and margin. These are the engine's own expected total and home
       margin, from a model fitted on seasons before S that reads no price.
  The family is M and O, each judged against A.

  Point in time. Closing lines are known at kickoff. nfl_model's
  predictions for season S come from models fitted on seasons before S,
  on features built before each kickoff (nfl_features). Each arm's
  coefficients for season S are fitted on the first touchdowns of seasons
  2003 to S - 1 only (nfl_first_td.walk_forward, TRAIN_FROM 2003: the first
  season nfl_model predicts out of sample). Live, M would read the lines at
  the run, before kickoff (the books' consensus, else the schedule's posted
  line), and O the model's numbers for the game.

  The rows. Every game of 2006-2025, regular season and playoffs, with a
  first-touchdown row, a closing total and spread, and nfl_model's
  total_pred and margin. Every arm is scored on the same rows and trained
  on the same rows (seasons 2003 to S - 1 with all of these). A neutral-site
  game keeps the schedule's home side.

  The measure. Per game, the three-way log loss: -log of the chance given
  to what happened (home first, away first, or no touchdown). For each
  game, d = loss(arm) - loss(A).

  The rule. An arm passes only if BOTH
    (a) over the pooled rows, the upper end of the bootstrap interval of
        mean d is below 0. The interval is two-sided at alpha 0.025 per
        arm (0.05 shared by the two): 10,000 resamples of games, numpy
        default_rng(20261223), the same resamples for both arms,
        percentiles 1.25 and 98.75;
    (b) mean d <= 0 in 2006-2015 alone and in 2016-2025 alone.
  If both pass, the one with the lower pooled log loss ships. If one
  passes, that one ships. If neither passes, nothing is shown and the
  result is recorded as failed.

  Calibration, reported for every arm and shown beside the chance if one
  ships. Over the pooled rows:
    P(home first) in bins [0, .40), [.40, .45), [.45, .50), [.50, .55),
      [.55, .60), [.60, .65), [.65, .70), [.70, 1]: games, mean chance,
      and the share where home scored first;
    the likelier side's chance, max(P(home), P(away)), in bins [0, .55),
      [.55, .60), [.60, .65), [.65, 1]: games, mean chance, and the share
      where that side scored first;
    P(no TD): the mean chance against the share of games with none.
  Calibration is reported, never a reason to ship.

  Secondary, reported and never a reason to ship: each season's mean d;
  2026 to date (kickoff before 2026-12-23T00:00Z), each arm fitted on
  2003-2025; R, M's form with a0 = 0 and a1 = 1 fixed (each side's share of
  the expected points, unfitted) with M's k; each season's fitted
  coefficients; the likelier side's hit rate per arm.

  Smallest detectable effect (G1-03: from --dry-run, which reads no judged
  outcome. Each arm is fitted once on 2003-2005, which are never judged,
  and nfl_first_td.FirstTd.predict gives its chances on the judged rows.
  The SE is the three-way form of scripts/power_check.predicted_se (equal
  to it for two outcomes), each game its own event, with M's chances as the
  outcome chances; 80% power at z = 2.2414):
    M  0.01292 log loss (predicted SE 0.00419, 5431 games)
    O  0.01002 log loss (predicted SE 0.00325, 5431 games)
  Fitted on three seasons only, the dry run's chances may spread wider
  than the walk-forward's, which would make these numbers larger than the
  test's own. The kind "NFL first touchdown log loss" has no past effects
  (scripts/registered/registry.json), so there is no yardstick to compare
  with. A fail smaller than these is not evidence that the lines say
  nothing about the first touchdown.

  One run; the result file is never overwritten. The plan's text and the
  inputs (the scored table's input and outcome columns for every game that
  kicked off before 2026-12-23T00:00Z, and nfl_first_td.py) are hashed into
  first_td_test_plan.sha256 at registration, and main() refuses to run if
  either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in first_td_test_plan.sha256 and main() refuses to
run if it moves.

  * Registered 9286a3e, 2026-12-23 (sha256 d609a1edea67...), committed and
    pushed before the run.
  * The run, once, 2026-12-23 (first_td_test.json): 5,431 games of
    2006-2025 (home first 3,019, away 2,381, no touchdown 31).
  * Both arms PASS. Log loss A 0.71795, M 0.69952, O 0.70176.
      M  d -0.01844, interval -0.02525 to -0.01154; 2006-2015 -0.01767,
         2016-2025 -0.01917
      O  d -0.01619, interval -0.02214 to -0.01029; 2006-2015 -0.01619,
         2016-2025 -0.01619
    VERDICT: M ships (the lower pooled log loss). Every season but 2006
    (+0.035, the first fold, fitted on 801 games) was better for M.
  * Calibration of M (pooled): the likelier side was given 60.4% on
    average and scored first in 59.5% of the games. Its top bins were a
    little high: given 62.5%, scored 58.7% (1,050 games); given 70.8%,
    scored 67.5% (1,277). The app prints these bins beside the chance, from
    this file. P(no TD) said 0.52%, 0.57% happened.
  * Secondary: 2026 to date (224 games, each arm fitted on 2003-2025):
    M -0.0222, O -0.0229 against A; M's likelier side was given 58.9% and
    scored first 58.9%. R, the unfitted share of expected points, -0.0164
    (between A and M). M's 2026 coefficients (fitted on 6,232 games of
    2003-2025): k 0.1210, a0 0.0999, a1 1.538 - steeper than the even
    race (a1 = 1) and a home lean beyond the line.
  * The plan's caution on the dry run held: the bootstrap SE was 0.00309
    for M and 0.00264 for O, under the dry run's predicted 0.00419 and
    0.00325.

    python nfl/engine/experiments/first_td_test.py [--dry-run | --register]
"""
import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nfl_first_td as nft  # noqa: E402

PLAN_FILE = Path(__file__).with_name("first_td_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
CUT = pd.Timestamp("2026-12-23T00:00:00Z")
JUDGED = (2006, 2025)
PARTS = {"2006-2015": (2006, 2015), "2016-2025": (2016, 2025)}
DRY_TRAIN = (2003, 2005)
ALPHA = 0.025
Z = 2.2414                  # two-sided, alpha 0.025
POWER_Z = 0.841621
RESAMPLES = 10000
CHUNK = 250
SEED = 20261223
# arm: (kind, total column, spread column)
ARMS = {"A": ("constant", "total_line", "spread_line"),
        "M": ("points", "total_line", "spread_line"),
        "O": ("points", "total_pred", "margin")}
FAMILY = ("M", "O")
INPUT_COLUMNS = ["game_id", "season", "week", "game_type", "kickoff", "spread_line", "total_line",
                 "margin", "total_pred", "first_td_side"]
HOME_EDGES = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
LIKELIER_EDGES = (0.55, 0.60, 0.65)
KIND = "NFL first touchdown log loss"


# ---------------------------------------------------------------- registration

def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes(f):
    """The scored table's inputs and outcome for every game before CUT, as
    text, and the module the arms are fitted with."""
    rows = f[kicked(f)][INPUT_COLUMNS].copy()
    rows["kickoff"] = rows["kickoff"].astype(str)
    for c in ("spread_line", "total_line", "margin", "total_pred"):
        rows[c] = rows[c].map(lambda v: "" if v != v else f"{float(v):.6f}")
    rows["first_td_side"] = rows["first_td_side"].map(lambda v: "?" if not isinstance(v, str) else v)
    body = rows.sort_values("game_id").to_csv(index=False, lineterminator="\n").encode()
    return {"rows": hashlib.sha256(body).hexdigest(),
            "nfl_first_td.py": hashlib.sha256(Path(nft.__file__).read_bytes()).hexdigest()}


def check_plan(f, path=PLAN_FILE, register=False):
    current, inputs = plan_sha256(), input_hashes(f)
    if "@@" in plan_text():
        raise SystemExit("the plan still holds a placeholder (@@): fill it from --dry-run first")
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        moved = [k for k, v in stored["inputs"].items() if inputs.get(k) != v]
        if moved:
            raise SystemExit(f"inputs moved since registration: {moved}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of first_td_test plan_text() and of its inputs, written before the run; "
                      "main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the rows

def frame():
    """One row per game: the closing lines, nfl_model's walk-forward total
    and margin, and the first touchdown's side (NaN where none is on file)."""
    import nfl_model as nm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = nm.feature_frame()
        preds = nm.walk_forward(f)
    out = f[["game_id", "season", "week", "game_type", "kickoff", "home", "away", "spread_line",
             "total_line"]].copy()
    out["margin"] = preds["margin"].astype(float)
    out["total_pred"] = preds["total_pred"].astype(float)
    side = nft.load().set_index("game_id")["first_td_side"]
    out["first_td_side"] = out["game_id"].map(side).astype(object)
    return out.reset_index(drop=True)


def kicked(f):
    return (pd.to_datetime(f["kickoff"], utc=True, errors="coerce") < CUT).to_numpy()


def usable(f):
    """Rows with every arm's inputs."""
    return f[["spread_line", "total_line", "margin", "total_pred"]].notna().all(axis=1)


def judged(f, lo=JUDGED[0], hi=JUDGED[1]):
    return (usable(f) & nft.labelled(f) & f["season"].between(lo, hi)).to_numpy() & kicked(f)


# ---------------------------------------------------------------- power

def predicted_se3(base, arm, q):
    """The predicted SE of mean(loss(arm) - loss(base)) when each game's
    outcome is drawn from q: (n, k) arrays of chances, each game its own
    event. For k = 2 this is scripts/power_check.predicted_se."""
    base, arm, q = (np.clip(np.asarray(x, float), 1e-12, 1) for x in (base, arm, q))
    d = np.log(base / arm)
    e = (q * d).sum(axis=1)
    v = (q * d * d).sum(axis=1) - e * e
    return float(math.sqrt(v.sum() + ((e - e.mean()) ** 2).sum()) / len(e))


def _three(p):
    return np.column_stack([p["p_home"], p["p_away"], p["p_none"]])


def dry_run(f=None):
    """Each arm fitted once on DRY_TRAIN (never judged) and applied to the
    judged rows; no judged outcome is read."""
    f = frame() if f is None else f
    ok = usable(f)
    train = f[ok & nft.labelled(f) & f["season"].between(*DRY_TRAIN)]
    rows = f[(ok & f["season"].between(*JUDGED)).to_numpy() & kicked(f)]
    chances = {}
    for arm, (kind, total, spread) in ARMS.items():
        m = nft.fit(train, kind, total, spread)
        ph, pa, pn = m.predict(rows[total], rows[spread])
        chances[arm] = np.column_stack([ph, pa, pn])
    out = {"train_games": int(len(train)), "rows": int(len(rows)), "z": Z, "kind": KIND}
    for arm in FAMILY:
        se = predicted_se3(chances["A"], chances[arm], chances["M"])
        mde = (Z + POWER_Z) * se
        out[arm] = {"predicted_se": se, "mde": mde,
                    "line": f"{mde:.5f} log loss (predicted SE {se:.5f}, {len(rows)} games)"}
    return out


# ---------------------------------------------------------------- scoring

def bins(p, edges):
    return np.searchsorted(np.asarray(edges, float), np.asarray(p, float), side="right")


def reliability(p, hit, edges):
    """Per bin of `p` (edges inside 0-1): games, mean chance, observed share."""
    p, hit = np.asarray(p, float), np.asarray(hit, float)
    b = bins(p, edges)
    bounds = (0.0,) + tuple(edges) + (1.0,)
    out = []
    for i in range(len(edges) + 1):
        m = b == i
        out.append({"from": bounds[i], "to": bounds[i + 1], "games": int(m.sum()),
                    "mean_chance": float(p[m].mean()) if m.any() else None,
                    "observed": float(hit[m].mean()) if m.any() else None})
    return out


def calibration(p, side):
    """THE calibration block for one arm's chances on scored rows."""
    side = np.asarray(side, object)
    ph, pa, pn = (np.asarray(p[k], float) for k in ("p_home", "p_away", "p_none"))
    like_home = ph >= pa
    like = np.where(like_home, ph, pa)
    like_hit = np.where(like_home, side == "home", side == "away")
    return {"home": reliability(ph, side == "home", HOME_EDGES),
            "likelier": reliability(like, like_hit, LIKELIER_EDGES),
            "likelier_overall": {"games": int(len(side)), "mean_chance": float(like.mean()),
                                 "observed": float(like_hit.mean())},
            "none": {"mean_chance": float(pn.mean()), "observed": float((side == "").mean())}}


def bootstrap(ds, n, resamples=RESAMPLES, seed=SEED, chunk=CHUNK):
    """{arm: array of resampled means}, the same game resamples for every arm."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ds}
    done = 0
    while done < resamples:
        size = min(chunk, resamples - done)
        idx = rng.integers(0, n, size=(size, n))
        for k, d in ds.items():
            out[k].append(d[idx].mean(axis=1))
        done += size
    return {k: np.concatenate(v) for k, v in out.items()}


def rule(pooled_hi, parts):
    a = pooled_hi < 0
    b = all(p["rows"] > 0 and p["mean"] <= 0 for p in parts.values())
    return {"a": bool(a), "b": bool(b), "pass": bool(a and b)}


def decide(results):
    """The arm that ships (lower pooled log loss among those that pass), or None."""
    passed = [k for k in FAMILY if results[k]["rule"]["pass"]]
    if not passed:
        return None
    return min(passed, key=lambda k: results[k]["log_loss"])


def run(f=None):
    t0 = time.time()
    f = frame() if f is None else f
    ok = usable(f)
    preds = {}
    for arm, (kind, total, spread) in ARMS.items():
        preds[arm] = nft.walk_forward(f, kind, total, spread, start=JUDGED[0], end=int(f["season"].max()),
                                      usable=ok)
    # R: M's k with a0 = 0, a1 = 1 (the share of expected points, unfitted).
    r = pd.DataFrame(np.nan, index=f.index, columns=["p_home", "p_away", "p_none"])
    for season, m in preds["M"].attrs["models"].items():
        rows = (f["season"] == season) & ok
        fixed = nft.FirstTd("points", {"k": m.params["k"], "a0": 0.0, "a1": 1.0}, m.games)
        ph, pa, pn = fixed.predict(f.loc[rows, "total_line"], f.loc[rows, "spread_line"])
        r.loc[rows, "p_home"], r.loc[rows, "p_away"], r.loc[rows, "p_none"] = ph, pa, pn
    preds["R"] = r
    side = f["first_td_side"].to_numpy(object)
    loss = {k: nft.log_loss(p["p_home"].to_numpy(float), p["p_away"].to_numpy(float),
                            p["p_none"].to_numpy(float), side) for k, p in preds.items()}
    sel = judged(f) & np.all([preds[k]["p_home"].notna().to_numpy() for k in preds], axis=0)
    season = f["season"].to_numpy()
    n = int(sel.sum())
    arms = list(FAMILY) + ["R"]
    ds = {k: (loss[k] - loss["A"])[sel] for k in arms}
    boot = bootstrap(ds, n)
    late = (usable(f) & nft.labelled(f) & (f["season"] == 2026)).to_numpy() & kicked(f)
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cut": str(CUT),
           "judged": list(JUDGED), "alpha": ALPHA, "z": Z, "resamples": RESAMPLES, "seed": SEED,
           "rows": n, "seasons": int(len(set(season[sel]))),
           "outcomes": {"home": int((side[sel] == "home").sum()), "away": int((side[sel] == "away").sum()),
                        "none": int((side[sel] == "").sum())},
           "log_loss": {k: float(loss[k][sel].mean()) for k in preds},
           "calibration": {k: calibration({c: preds[k][c].to_numpy(float)[sel] for c in ("p_home", "p_away", "p_none")},
                                          side[sel]) for k in preds}}
    results = {}
    for k in arms:
        d = loss[k] - loss["A"]
        lo, hi = (float(x) for x in np.percentile(boot[k], [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)]))
        parts = {}
        for name, (a, b) in PARTS.items():
            m = sel & (season >= a) & (season <= b)
            parts[name] = {"rows": int(m.sum()), "mean": float(d[m].mean()) if m.any() else None,
                           "log_loss": float(loss[k][m].mean()) if m.any() else None,
                           "log_loss_A": float(loss["A"][m].mean()) if m.any() else None}
        results[k] = {"log_loss": float(loss[k][sel].mean()),
                      "pooled": {"rows": n, "mean": float(ds[k].mean()), "lo": lo, "hi": hi,
                                 "se_boot": float(boot[k].std(ddof=1))},
                      "parts": parts,
                      "by_season": {int(s): float(d[sel & (season == s)].mean())
                                    for s in sorted(set(season[sel]))},
                      "season_2026": {"rows": int(late.sum()),
                                      "mean": float(d[late].mean()) if late.any() else None,
                                      "log_loss": float(loss[k][late].mean()) if late.any() else None,
                                      "log_loss_A": float(loss["A"][late].mean()) if late.any() else None}}
        if k in FAMILY:
            results[k]["rule"] = rule(hi, parts)
    out["results"] = results
    out["season_2026_calibration"] = {k: calibration({c: preds[k][c].to_numpy(float)[late] for c in ("p_home", "p_away", "p_none")},
                                                     side[late]) for k in ("A", "M", "O")} if late.any() else None
    out["models"] = {k: {int(s): m.to_dict() for s, m in preds[k].attrs["models"].items()} for k in ARMS}
    ship = decide(results)
    out["verdict"] = {"ship": ship, "passed": [k for k in FAMILY if results[k]["rule"]["pass"]],
                      "failed": [k for k in FAMILY if not results[k]["rule"]["pass"]]}
    out["registry"] = [{"arm": k, "kind": KIND, "n": n, "effect": results[k]["pooled"]["mean"],
                        "lo": results[k]["pooled"]["lo"], "hi": results[k]["pooled"]["hi"], "alpha": ALPHA,
                        "se": results[k]["pooled"]["se_boot"], "better": "lower"} for k in FAMILY]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def summary(out):
    lines = [f"rows {out['rows']} ({out['outcomes']}), log loss " +
             ", ".join(f"{k} {v:.5f}" for k, v in out["log_loss"].items())]
    for k, r in out["results"].items():
        p = r["pooled"]
        lines.append(f"  {k}: d {p['mean']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] parts " +
                     ", ".join(f"{n} {v['mean']:+.5f}" for n, v in r["parts"].items()) +
                     (f"  rule {r['rule']}" if "rule" in r else "  (secondary)"))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power estimate only; reads no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    f = frame()
    if a.dry_run:
        print(json.dumps(dry_run(f), indent=1))
        return 0
    if a.register:
        print(json.dumps(check_plan(f, register=True), indent=1))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    stored = check_plan(f)
    result = run(f)
    result.update(plan_sha256=stored["sha256"], plan_registered_at=stored["registered_at"],
                  inputs=stored["inputs"], plan=plan_text())
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(summary(result))
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
