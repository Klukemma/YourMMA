"""The vacated design, as shared code for the touchdown and yards tests
registered after experiments/vacated_usage_test.py (r1_B and r1_A ideas:
B1-06, B1-08/C1-08, B1-09, B1-13, B1-14, B1-15, B1-16, B1-20, A1-13).
Nothing here is a test: each test module holds its own plan, features and
family, and hashes THIS FILE's bytes with its inputs at registration, so a
change here after a test is registered stops that test from running.

THE DESIGN, as vacated_usage_test.py ran it (the approver's ruling: "the
vacated design" is that test exactly as written, with z set for the family
size, the 2026-alone check included):

  baseline   the shipped model, refitted here: the touchdown model is
             nfl_td.FEATURES with nfl_td's learner (StandardScaler +
             logistic, C = nfl_td.LOGISTIC_C); a yards model is nfl_props'
             ridge on nfl_props.ridge_columns(stat). Each must equal the
             engine's own walk-forward (nfl_td.walk_forward "logistic",
             nfl_props.walk_forward "<stat>_ridge") on every row to 1e-6,
             or nothing is scored.
  candidate  the baseline's columns plus the test's, the same learner, the
             same walk-forward: season S fitted on 2013 (nfl_td.TRAIN_FROM)
             to S - 1.
  rows       seasons 2014-2026, labelled, kickoff before the test's cut.
             Touchdowns: every nfl_td row (a player-game with an offensive
             snap). Yards: the rows nfl_props measures the stat on
             (nfl_props.measured).
  measure    candidate minus baseline per row: log loss (touchdowns),
             absolute error in yards (yards); the mean and its standard
             error clustered by game (nfl_backtest.paired_diff).
  rule       a candidate passes only if BOTH
               (a) pooled 2014-2026: mean + z x SE(game) < 0, z the
                   two-sided 1 - 0.05/k normal quantile for a family of k;
               (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and
                   2026 alone.

THE SMALLEST DETECTABLE EFFECT (G1-03), from --dry-run, which reads no
judged row's outcome: the fits learn from the seasons before the one they
project, as the walk-forward does, but no error on a judged row is
computed.
  touchdowns  scripts/power_check.predicted_se of the candidate against the
              baseline, with the baseline's chance as the outcome chance,
              grouped by game, on the judged rows;
  yards       the baseline's in-sample residuals on 2013 (a season that
              trains and is never scored), drawn within the same fifth of
              the projection, added to the judged rows' baseline
              projections SIMS times; d scored against those simulated
              yards, its game-clustered SE averaged;
  mde = (z + 0.8416) x SE: 80% power at the family's z.
"""

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ENGINE = Path(__file__).resolve().parents[1]
ROOT = ENGINE.parents[1]
for p in (ENGINE, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import nfl_backtest as bt  # noqa: E402
import nfl_data as nd      # noqa: E402
import nfl_props as npr    # noqa: E402
import nfl_td as nt        # noqa: E402

HERE = Path(__file__)
SPAN = (2014, 2026)
PARTS = {"2014-2019": (2014, 2019), "2020-2025": (2020, 2025), "2026": (2026, 2026)}
POWER_Z = 0.841621
SIMS = 40
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
REGISTRY = ROOT / "scripts" / "registered" / "registry.json"


def z_family(k):
    """The two-sided 1 - 0.05/k normal quantile."""
    return float(norm.ppf(1 - 0.05 / (2 * k)))


# ---------------------------------------------------------------- registration

def plan_text(doc):
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes(inputs):
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in inputs.items()}


def check_plan(path, doc, inputs, name, register=False):
    """Refuse to run if the plan or an input moved since registration;
    `register` writes the registration (once, before any run)."""
    current, hashes = plan_sha256(doc), input_hashes(inputs)
    if "@@" in plan_text(doc):
        raise SystemExit("the plan still holds a placeholder (@@...@@): fill it from --dry-run first")
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        moved = [k for k, v in stored["inputs"].items() if hashes.get(k) != v]
        if moved:
            raise SystemExit(f"input files moved since registration: {moved}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": hashes,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": f"sha256 of {name} plan_text() and of its input files, written before the run; "
                      "main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def write_once(out, result):
    if out.exists():
        raise SystemExit(f"{out.name} exists: this test runs once")
    out.write_text(json.dumps(result, indent=1, default=float) + "\n")


# ---------------------------------------------------------------- touchdowns

def td_fit(train, cols):
    est = make_pipeline(StandardScaler(), LogisticRegression(C=nt.LOGISTIC_C, max_iter=3000))
    est.fit(nt._x(train, cols), train["scored"].astype(int).to_numpy())
    return est


def td_walk(frame, cols, span=SPAN):
    """Walk-forward chances of `cols` with nfl_td's learner."""
    out = pd.Series(np.nan, index=frame.index)
    ok = nt.labelled(frame)
    for season in range(span[0], span[1] + 1):
        test = frame["season"] == season
        train = frame[ok & frame["season"].between(nt.TRAIN_FROM, season - 1)]
        if not test.any() or not len(train):
            continue
        out[test] = td_fit(train, cols).predict_proba(nt._x(frame[test], cols))[:, 1]
    return out


def td_baseline(frame, span=SPAN):
    """(baseline chances, check): nfl_td.FEATURES refitted here against
    nfl_td.walk_forward's own "logistic" column."""
    mine = td_walk(frame, list(nt.FEATURES), span)
    shipped = nt.walk_forward(frame, start=span[0], end=span[1], kinds=("logistic",))["logistic"]
    both = mine.notna() | shipped.notna()
    gap = float(np.nanmax(np.abs((mine - shipped)[both].to_numpy(float)))) if both.any() else float("nan")
    ok = bool((mine.notna() == shipped.notna()).all() and gap <= 1e-6)
    return mine, {"ok": ok, "max_abs_gap": gap}


def td_rows(frame, pb, pc, cut, span=SPAN):
    kick = pd.to_datetime(frame["kickoff"], utc=True, errors="coerce")
    return (nt.labelled(frame) & frame["season"].between(*span) & (kick < cut)
            & pb.notna() & pc.notna()).to_numpy()


def log_loss_rows(p, y):
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def td_dry_run(frame, pb, pc, cut, z, kind="NFL touchdown log loss"):
    """The smallest detectable effect from the predictions alone (no
    outcome read): scripts/power_check.predicted_se, game-grouped."""
    import power_check as pc_
    kick = pd.to_datetime(frame["kickoff"], utc=True, errors="coerce")
    sel = (frame["season"].between(*SPAN) & (kick < cut) & pb.notna() & pc.notna()).to_numpy()
    b, c = pb.to_numpy(float)[sel], pc.to_numpy(float)[sel]
    se = pc_.predicted_se(b.tolist(), c.tolist(), b.tolist(), frame["game_id"].to_numpy()[sel].tolist())
    return _mde_line(se, z, int(sel.sum()), int(frame.loc[sel, "game_id"].nunique()), kind, "log loss")


def _mde_line(se, z, rows, games, kind, unit):
    mde = (z + POWER_Z) * se
    yard = None
    if REGISTRY.exists():
        yard = ((json.loads(REGISTRY.read_text()).get("kinds") or {}).get(kind) or {}).get("yardstick")
    out = {"predicted_se": se, "mde": mde, "z": z, "rows": rows, "games": games, "kind": kind,
           "yardstick": yard}
    out["line"] = (f"{mde:.5f} {unit} (predicted SE {se:.5f}, {rows} rows in {games} games, "
                   f"80% power at z = {z:.4f})")
    if yard is None:
        out["line"] += f"; no yardstick for '{kind}' (fewer than 3 past effects)"
    elif mde > yard:
        out["line"] += (f"; the typical past effect of this kind is {yard:.5f}: underpowered, a fail "
                        "is not evidence of no effect")
    else:
        out["line"] += f"; the typical past effect of this kind is {yard:.5f}: this test can see it"
    return out


# ---------------------------------------------------------------- yards

def yards_walk(pf, stat, cols, span=SPAN):
    """Walk-forward projections of `cols` with nfl_props' ridge, on the
    rows the stat applies to."""
    out = pd.Series(np.nan, index=pf.index)
    for season in range(span[0], span[1] + 1):
        in_season = pf["season"] == season
        train = pf[pf["season"].between(npr.TRAIN_FROM, season - 1)]
        train = train[npr.labelled(train) & npr.trains_on(train, stat)]
        test = in_season & npr.applies(pf, stat)
        if not test.any() or not len(train):
            continue
        est = npr._RootRidge()
        with npr.threadpool_limits(1, user_api="openmp"):
            est.fit(npr._x(train, cols), train[npr.YARDS[stat]].to_numpy(float))
        out[test] = npr.PropModel(stat, "ridge", est, list(cols), len(train)).predict(pf[test])
    return out


def yards_baseline(pf, stat, span=SPAN):
    mine = yards_walk(pf, stat, npr.ridge_columns(stat), span)
    shipped = npr.walk_forward(pf, start=span[0], end=span[1], kinds=("ridge",), stats=(stat,))[f"{stat}_ridge"]
    both = mine.notna() | shipped.notna()
    gap = float(np.nanmax(np.abs((mine - shipped)[both].to_numpy(float)))) if both.any() else float("nan")
    ok = bool((mine.notna() == shipped.notna()).all() and gap <= 1e-6)
    return mine, {"ok": ok, "max_abs_gap": gap}


def yards_rows(pf, stat, pb, pc, cut, span=SPAN):
    kick = pd.to_datetime(pf["kickoff"], utc=True, errors="coerce")
    return (npr.labelled(pf) & npr.measured(pf, stat) & pf["season"].between(*span) & (kick < cut)
            & pb.notna() & pc.notna()).to_numpy()


def yards_dry_run(pf, stat, pb, pc, cut, z, kind, sims=SIMS, seed=0):
    """The smallest detectable effect without a judged outcome: 2013's
    in-sample residuals (a season never scored), drawn by fifth of the
    projection onto the judged rows' baseline projections."""
    y_col = npr.YARDS[stat]
    t13 = pf[(pf["season"] == nt.TRAIN_FROM) & npr.labelled(pf) & npr.trains_on(pf, stat)]
    cols = npr.ridge_columns(stat)
    est = npr._RootRidge()
    with npr.threadpool_limits(1, user_api="openmp"):
        est.fit(npr._x(t13, cols), t13[y_col].to_numpy(float))
    m13 = t13[npr.measured(t13, stat)]
    p13 = npr.PropModel(stat, "ridge", est, list(cols), len(t13)).predict(m13)
    r13 = m13[y_col].to_numpy(float) - p13
    edges = np.quantile(p13, [0.2, 0.4, 0.6, 0.8])
    bins13 = np.searchsorted(edges, p13)
    kick = pd.to_datetime(pf["kickoff"], utc=True, errors="coerce")
    sel = (npr.measured(pf, stat) & pf["season"].between(*SPAN) & (kick < cut) & pb.notna()
           & pc.notna()).to_numpy()
    b, c = pb.to_numpy(float)[sel], pc.to_numpy(float)[sel]
    games = pf["game_id"].to_numpy()[sel]
    bins = np.searchsorted(edges, b)
    pools = [r13[bins13 == k] for k in range(5)]
    rng = np.random.default_rng(seed)
    ses = []
    for _ in range(sims):
        y = b.copy()
        for k in range(5):
            m = bins == k
            y[m] += rng.choice(pools[k], size=int(m.sum()), replace=True)
        if stat != "rush":
            y = np.maximum(y, 0.0)
        ses.append(bt.paired_diff(np.abs(c - y) - np.abs(b - y), games)["se_game"])
    return _mde_line(float(np.mean(ses)), z, int(sel.sum()), int(len(set(games))), kind, "yards")


# ---------------------------------------------------------------- judging

def rule(pooled, parts, z):
    se = pooled.get("se_game")
    upper = pooled["diff"] + z * se if se is not None else None
    a = upper is not None and upper < 0
    b = all(p["rows"] > 0 and p["diff"] <= 0 for p in parts.values())
    return {"pooled_upper": upper, "a": bool(a), "b": bool(b), "pass": bool(a and b)}


def _paired(d, g):
    return bt.paired_diff(d, g) if len(d) > 1 else {"rows": int(len(d)), "games": int(len(set(g))),
                                                      "diff": float(d.mean()) if len(d) else None,
                                                      "se": None, "se_game": None}


def judge(frame, d, sel, z, masks=None):
    """The rule's numbers and the secondaries for one candidate. `d`: per-row
    differences (NaN outside `sel`); `masks`: {name: boolean array} of
    secondary slices, reported and never a reason to ship."""
    season = frame["season"].to_numpy()
    gid = frame["game_id"].to_numpy()
    pooled = _paired(d[sel], gid[sel])
    parts = {}
    for name, (lo, hi) in PARTS.items():
        m = sel & (season >= lo) & (season <= hi)
        parts[name] = _paired(d[m], gid[m]) if m.any() else {"rows": 0, "diff": None}
    pos = frame["position"].to_numpy()
    out = {"pooled": pooled, "parts": parts, "rule": rule(pooled, parts, z),
           "by_season": {int(s): float(d[sel & (season == s)].mean())
                         for s in range(SPAN[0], SPAN[1] + 1) if (sel & (season == s)).any()},
           "by_position": {p: _paired(d[sel & (pos == p)], gid[sel & (pos == p)])
                           for p in nt.POSITIONS if (sel & (pos == p)).sum() > 1}}
    for name, m in (masks or {}).items():
        m = sel & np.asarray(m, bool)
        out[name] = _paired(d[m], gid[m]) if m.sum() > 1 else {"rows": int(m.sum()), "diff": None}
    return out


def score_td(frame, pb, pc, cut, z, masks=None):
    sel = td_rows(frame, pb, pc, cut)
    y = frame["scored"].to_numpy(float)
    b, c = pb.to_numpy(float), pc.to_numpy(float)
    d = np.full(len(frame), np.nan)
    d[sel] = log_loss_rows(c[sel], y[sel]) - log_loss_rows(b[sel], y[sel])
    out = judge(frame, d, sel, z, masks)
    rows = frame[sel]
    out.update(log_loss={"base": float(log_loss_rows(b[sel], y[sel]).mean()),
                         "candidate": float(log_loss_rows(c[sel], y[sel]).mean())},
               top3={"base": nt.top_picks(rows, b[sel], 3), "candidate": nt.top_picks(rows, c[sel], 3)})
    return out, sel


def score_yards(pf, stat, pb, pc, cut, z, masks=None):
    sel = yards_rows(pf, stat, pb, pc, cut)
    y = pf[npr.YARDS[stat]].to_numpy(float)
    b, c = pb.to_numpy(float), pc.to_numpy(float)
    d = np.full(len(pf), np.nan)
    d[sel] = np.abs(c[sel] - y[sel]) - np.abs(b[sel] - y[sel])
    out = judge(pf, d, sel, z, masks)
    out.update(mae={"base": float(np.abs(b[sel] - y[sel]).mean()), "candidate": float(np.abs(c[sel] - y[sel]).mean())},
               over={"base": float((y[sel] > b[sel]).mean()), "candidate": float((y[sel] > c[sel]).mean())})
    return out, sel


def summary_line(name, r):
    if not r.get("scored", True):
        return f"  {name}: not scored {r.get('checks')}"
    p = r["pooled"]
    return (f"  {name}: pooled {p['diff']:+.6f} (SE {p['se_game']:.6f}, upper {r['rule']['pooled_upper']:+.6f}) "
            + " ".join(f"{k} {v['diff']:+.6f}" for k, v in r["parts"].items() if v.get("diff") is not None)
            + f"  a={r['rule']['a']} b={r['rule']['b']} -> {'PASS' if r['rule']['pass'] else 'fail'}")


def merge_columns(frame, extra, cols, key=("game_id", "gsis_id"), fill=0.0):
    """`frame` with `cols` of `extra` joined on `key` (one row each), missing
    filled with `fill`."""
    key = list(key)
    f = frame.merge(extra[key + list(cols)], on=key, how="left", validate="many_to_one")
    for c in cols:
        f[c] = f[c].astype(float).fillna(fill)
    return f


def load_core():
    """games, nfl_td lines, nfl_td's frame and state - the shipped frame."""
    games = nd.load_games()
    lines = nt.load_lines()
    frame, state = nt.build_with_state(games, lines)
    return games, lines, frame, state


def yards_frame(games, state):
    return npr.build(games, npr.load_lines(), listed=state["listed"])


def nan_safe(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x
