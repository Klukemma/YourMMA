"""Picks before the price is posted: ratings read off the market's prices of
each club's earlier matches (soccer_price_ratings) against the model alone.
One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-24, before any chance of this
candidate was scored against a result.

  The question. A match with no price posted yet is picked by the model
  alone (the shots-based ratings, soccer_model.predict as the predict run
  calls it). Live, those picks are the app's weakest: the European
  divisions' "model" cell of the Record tab read 1.055 log loss on 315
  settled picks on 2026-12-24, against 0.93-0.99 for the picks read off a
  price. Is a forecast from the market's prices of each club's EARLIER
  matches better than the model alone, on every league whose unpriced
  matches get the model alone's pick (soccer_leagues.model_alone(): all 37
  in the app)?

  The candidate (soccer_price_ratings, its notes; constants fixed there and
  never tuned on results: KH, KC, K_CAP, H0, REST_CAP, NEWCOMER_AFTER,
  MIN_OFFSETS, DEFAULT_OFFSET, REFIT_MONTHS): one rating per club and
  league moved after each priced match toward the strength gap its price
  implied, and an ordered logit refitted every 1 January and 1 July on
  every earlier match (every league pooled; a league's first season on
  file only warms up).

  The choice, on DEV only (each league's own: 2006-2015 for the European
  divisions, 2013-2018 for the extra leagues; soccer_backtest.periods_for).
  Every combination of
    k        0.15, 0.25, 0.35       (how far one price moves a rating)
    shrink   0.0, 0.2               (pull toward the league's mean each season)
    blend    no, yes                (the model alone's own gap as a second input)
    rest     no, yes                (the two clubs' rest-day gap as an input)
  - 24 - is scored on the DEV rows of every judged league pooled (mean
  three-way log loss); the lowest is chosen (ties: the first in that order).

  The rows. Every match of a judged league in one of its periods with a
  result (H D A), a model-alone chance, a base rate (soccer_scores.baseline,
  as the league measurement reads it) and a candidate chance - the same rows
  for every arm. A match's own price is never read for its own chance.

  The measure, on CONFIRM (each league's own: 2016-2025, 2019-2025), with
  the choice frozen. Per row the three-way log loss; d = candidate's less
  the model alone's. Mean d, its standard error clustered by ISO week, and a
  95% interval from a cluster bootstrap over the weeks (2,000 resamples,
  seed 20261223; goals_data.bootstrap) - pooled, and for each group: the
  top five (soccer_data.TOP), the other European divisions, the extra
  leagues (soccer_data.EXTRA).

  The rule. PASS when CONFIRM has at least 20,000 rows AND the pooled
  interval's upper end is below 0. Then the candidate replaces the model
  alone for a group's unpriced matches only where that group's own upper
  end is also below 0, and in such a group only in a league where the
  candidate beat the league's base rates in BOTH its periods (the rule the
  model alone ships by today, soccer_leagues.rule_model_alone). Anything
  else: nothing ships but the record, in the README. Reported beside it,
  deciding nothing: the DEV table of all 24; per league n, mean d, both log
  losses and the base rate's; how often each arm's top outcome happened;
  on the CONFIRM rows that were priced, the market's own log loss beside
  both (how far from the price each still is); the candidate's calibration
  per outcome in tenths.

  One look. main() refuses to run if the result file exists, and checks
  the plan's hash and soccer_price_ratings.py's against the registration.
  --dry-run scores no result.

  If it passes, the app's "No price yet" cards in the shipped leagues read
  the candidate, labelled as read off the clubs' recent prices, with this
  test's numbers on the Method tab; the model alone stays beside every pick
  as it is.

  Smallest detectable effect: about 0.0012 nats a match, pooled
  (two-sided 95%, 80% power: scripts/power_check.mde of the standard error
  predicted from the chances alone - the market's no-vig price taken as the
  truth where posted, else the mean of the two arms - clustered by ISO
  week, on --dry-run's stand-in: DEV's 97,834 rows with k 0.25, shrink 0.0,
  no blend, no rest, 0.00046; scaled to CONFIRM's 106,188 rows with a
  result: 0.00044). A group's own is larger (fewer rows): the top five's
  about 0.003. No forecast for unpriced matches has been measured against
  the model alone here before.

POST-REGISTRATION NOTES - below this line; the hashed plan ends above.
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

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE.parents[1] / "scripts"))

import soccer_backtest as bt               # noqa: E402
import soccer_data as sd                   # noqa: E402
import soccer_leagues as slg               # noqa: E402
import soccer_model as smod                # noqa: E402
import soccer_price_ratings as spr         # noqa: E402
import soccer_scores as ssc                # noqa: E402
from experiments import goals_data as gd   # noqa: E402

PLAN_START = "PRE-REGISTERED PLAN"
PLAN_END = "POST-REGISTRATION NOTES"
PLAN_FILE = Path(__file__).with_name("price_ratings_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
MODULE = ENGINE / "soccer_price_ratings.py"

KS = (0.15, 0.25, 0.35)
SHRINKS = (0.0, 0.2)
BLENDS = (False, True)
RESTS = (False, True)
MIN_ROWS = 20000


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def module_sha256():
    return hashlib.sha256(MODULE.read_bytes()).hexdigest()


def group_of(code):
    return "top five" if code in sd.TOP else ("extra" if code in sd.EXTRA else "other European")


def ll3(p, y):
    p = np.asarray(p, float)
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))


# ---------------------------------------------------------------- inputs

def inputs(log=print):
    frame = sd.load_matches(leagues="all")
    log(f"   {len(frame):,} matches")
    preds = smod.predict(frame, leagues=slg.MODEL_LEAGUES)
    base = ssc.baseline(frame, list(sd.ALL_LEAGUES))
    return frame, preds, base


def period_mask(frame, which):
    """Rows of the judged leagues in each league's DEV (0) or CONFIRM (1)."""
    m = np.zeros(len(frame), bool)
    lg = frame["league"].to_numpy()
    s = frame["season"].to_numpy()
    for code in slg.model_alone():
        lo, hi = bt.periods_for(code)[which]
        m |= (lg == code) & (s >= lo) & (s <= hi)
    return m


def common(frame, preds, base, cand):
    return (frame["result"].isin(["H", "D", "A"]).to_numpy() & preds["p_h"].notna().to_numpy()
            & base["p_h"].notna().to_numpy() & np.isfinite(cand).all(axis=1))


def candidate(frame, preds, k, shrink, blend, rest, walks=None):
    key = (k, shrink)
    if walks is not None and key in walks:
        w = walks[key]
    else:
        w = spr.walk(frame, k, shrink)
        if walks is not None:
            walks[key] = w
    p, thetas = spr.chances(frame, w, preds, blend, rest, warm=spr.first_seasons(frame))
    return p, thetas


# ---------------------------------------------------------------- the steps

def choose(frame, preds, base, log=print):
    y = frame["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    dev = period_mask(frame, 0)
    walks, table, best, cands = {}, [], None, {}
    for k in KS:
        for shrink in SHRINKS:
            for blend in BLENDS:
                for rest in RESTS:
                    p, thetas = candidate(frame, preds, k, shrink, blend, rest, walks)
                    cands[(k, shrink, blend, rest)] = (p, thetas)
                    table.append({"k": k, "shrink": shrink, "blend": blend, "rest": rest, "p": p})
    # the same DEV rows for every combination: where every one has a chance
    ok = dev & frame["result"].isin(["H", "D", "A"]).to_numpy() & preds["p_h"].notna().to_numpy() \
        & base["p_h"].notna().to_numpy()
    for row in table:
        ok &= np.isfinite(row["p"]).all(axis=1)
    yy = y[ok].astype(int)
    out = []
    for row in table:
        ll = float(ll3(row["p"][ok], yy).mean())
        r = {k: row[k] for k in ("k", "shrink", "blend", "rest")}
        r["log_loss"] = ll
        out.append(r)
        if best is None or ll < best["log_loss"]:
            best = r
    model_ll = float(ll3(preds[["p_h", "p_d", "p_a"]].to_numpy(float)[ok], yy).mean())
    log(f"   DEV rows {int(ok.sum()):,}; chosen {best}; the model alone on them {model_ll:.5f}")
    key = (best["k"], best["shrink"], best["blend"], best["rest"])
    return out, best, cands[key], {"rows": int(ok.sum()), "model_alone": model_ll}


def judge(frame, preds, base, p_cand):
    y = frame["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    rows = period_mask(frame, 1) & common(frame, preds, base, p_cand)
    yy = y[rows].astype(int)
    pm = preds[["p_h", "p_d", "p_a"]].to_numpy(float)[rows]
    pb = base[["p_h", "p_d", "p_a"]].to_numpy(float)[rows]
    pc = p_cand[rows]
    lc, lm, lb = ll3(pc, yy), ll3(pm, yy), ll3(pb, yy)
    sub = frame.loc[rows]
    weeks = gd.week(sub["date"])
    groups = sub["league"].map(group_of).to_numpy()
    pooled = gd.bootstrap(lc - lm, weeks)
    by_group = {g: gd.bootstrap((lc - lm)[groups == g], weeks[groups == g])
                for g in ("top five", "other European", "extra")}
    passed = bool(rows.sum() >= MIN_ROWS and pooled["hi"] is not None and pooled["hi"] < 0)
    # per league, both periods against the base rates
    dev_rows = period_mask(frame, 0) & common(frame, preds, base, p_cand)
    per = {}
    for code in slg.model_alone():
        out = {"group": group_of(code)}
        for name, m in (("dev", dev_rows), ("confirm", rows)):
            sel = m & (frame["league"] == code).to_numpy()
            if not sel.any():
                out[name] = None
                continue
            ys = y[sel].astype(int)
            a = ll3(p_cand[sel], ys).mean()
            b = ll3(preds[["p_h", "p_d", "p_a"]].to_numpy(float)[sel], ys).mean()
            c = ll3(base[["p_h", "p_d", "p_a"]].to_numpy(float)[sel], ys).mean()
            out[name] = {"n": int(sel.sum()), "candidate": float(a), "model": float(b), "base": float(c),
                         "d": float(a - b)}
        out["beats_base_both"] = bool(out["dev"] and out["confirm"] and out["dev"]["candidate"] < out["dev"]["base"]
                                      and out["confirm"]["candidate"] < out["confirm"]["base"])
        per[code] = out
    ships = {}
    for code, v in per.items():
        g = v["group"]
        ships[code] = bool(passed and by_group[g]["hi"] is not None and by_group[g]["hi"] < 0 and v["beats_base_both"])
    # the market's own, on the priced CONFIRM rows (deciding nothing)
    q, _ = smod.market_price(frame)
    qq = q.to_numpy(float)[rows]
    pr = np.isfinite(qq).all(axis=1)
    market = {"rows": int(pr.sum()), "market": float(ll3(qq[pr], yy[pr]).mean()),
              "candidate": float(lc[pr].mean()), "model": float(lm[pr].mean())} if pr.any() else None
    hit = {name: float((p.argmax(axis=1) == yy).mean()) for name, p in (("candidate", pc), ("model", pm), ("base", pb))}
    cal = {}
    for k, name in enumerate(("home", "draw", "away")):
        b = np.clip((pc[:, k] * 10).astype(int), 0, 9)
        cal[name] = [{"tenth": i, "rows": int((b == i).sum()), "mean_p": float(pc[b == i, k].mean()),
                      "observed": float((yy[b == i] == k).mean())} for i in range(10) if (b == i).sum() >= 50]
    registry = [{"arm": "price ratings minus model alone", "kind": "soccer 1X2 log loss", "n": pooled["n"],
                 "effect": pooled["mean"], "lo": pooled["lo"], "hi": pooled["hi"], "alpha": 0.05, "se": pooled["se"],
                 "better": "lower"}]
    return {"verdict": "PASS" if passed else ("FAIL (too few rows)" if rows.sum() < MIN_ROWS else "FAIL"),
            "rule": f"CONFIRM n >= {MIN_ROWS} and the pooled bootstrap 95% upper end of mean d < 0; a group ships "
                    "where its own upper end < 0, a league of it where the candidate beat its base rates in both periods",
            "rows": int(rows.sum()), "log_loss": {"candidate": float(lc.mean()), "model": float(lm.mean()),
                                                  "base": float(lb.mean())},
            "pooled": pooled, "by_group": by_group, "by_league": per, "ships": ships, "market_rows": market,
            "top_outcome_happened": hit, "calibration": cal, "registry": registry}


# ---------------------------------------------------------------- registration

def predicted_se3(p0, p1, q, groups):
    """The predicted standard error of mean(loss(p1) - loss(p0)), three-way,
    rows resampled by group, from the chances alone (q: the outcome chances
    taken as true)."""
    p0 = np.clip(np.asarray(p0, float), 1e-12, 1)
    p1 = np.clip(np.asarray(p1, float), 1e-12, 1)
    dl = np.log(p0 / p1)                      # loss(p1) - loss(p0) per outcome
    ed = (q * dl).sum(axis=1)
    var = (q * dl ** 2).sum(axis=1) - ed ** 2
    n = len(ed)
    mean = ed.mean()
    keys, inv = np.unique(np.asarray(groups), return_inverse=True)
    v = np.bincount(inv, weights=var)
    c = np.bincount(inv, weights=ed - mean)
    return float(np.sqrt((v + c ** 2).sum()) / n)


def dry_run(log=print):
    """The predicted standard error from chances alone, on DEV's rows (the
    choosing period) with k 0.25, shrink 0.0, no blend, no rest; q the
    market's own where priced, else the mean of the two. Scores no result;
    scaled to CONFIRM's row count (rows with a result, not read)."""
    import power_check
    frame, preds, base = inputs(log)
    p, _ = candidate(frame, preds, 0.25, 0.0, False, False)
    rows = period_mask(frame, 0) & common(frame, preds, base, p)
    q, _ = smod.market_price(frame)
    qq = q.to_numpy(float)[rows]
    pm = preds[["p_h", "p_d", "p_a"]].to_numpy(float)[rows]
    pc = p[rows]
    qt = np.where(np.isfinite(qq).all(axis=1)[:, None], qq, (pm + pc) / 2)
    se = predicted_se3(pm, pc, qt, gd.week(frame.loc[rows, "date"]))
    conf = int((period_mask(frame, 1) & common(frame, preds, base, p)).sum())
    s = se * (rows.sum() / conf) ** 0.5
    return {"stand_in": "DEV rows, k 0.25, shrink 0.0, no blend, no rest", "rows": int(rows.sum()),
            "predicted_se": se, "smallest_detectable_effect": power_check.mde(se, 0.05),
            "confirm_rows": conf, "confirm_se": s, "confirm_smallest_detectable_effect": power_check.mde(s, 0.05)}


def check_plan(path=PLAN_FILE, register=False):
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        if stored["module_sha256"] != module_sha256():
            raise SystemExit("soccer_price_ratings.py differs from the registered one")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    if "SDE_PLACEHOLDER" in plan_text():
        raise SystemExit("the plan must state its smallest detectable effect (--dry-run) before registering")
    stored = {"sha256": current, "module_sha256": module_sha256(),
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of price_ratings_test plan_text() and of soccer_price_ratings.py, written before any "
                      "chance of the candidate was scored against a result; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def run(log=print):
    t0 = time.time()
    stored = check_plan()
    frame, preds, base = inputs(log)
    table, best, (p, thetas), dev = choose(frame, preds, base, log)
    result = dict(judge(frame, preds, base, p), chosen=best, dev_table=table, dev=dev,
                  thetas_latest=dict(list(thetas.items())[-2:]),
                  generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], plan=plan_text())
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1, default=float))
        return
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    check_plan()
    result = run()
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"], json.dumps({"pooled": result["pooled"], "by_group": result["by_group"]}, default=float))


if __name__ == "__main__":
    main()
