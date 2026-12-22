"""B1-01: blend our touchdown chance with the books' anytime-TD price?

    python nfl/engine/experiments/td_price_blend.py --dry-run   the plan's power line (no 2027 outcome read)
    python nfl/engine/experiments/td_price_blend.py --fit       after 2026 week 18 is graded: fit and freeze
    python nfl/engine/experiments/td_price_blend.py --score     after 2027 week 18 is graded: the test, once

PLAN (registered before any 2027 game; the sha256 of the text between the
markers is in td_price_blend_plan.sha256, and --fit and --score refuse to
run if it moved):
<<PLAN
Rows. One per player on a logged anytime-TD list of a regular-season game
logged before kickoff and graded (prediction_history.json, the side's whole
list when it was logged and graded, else its top three): our chance
(`prob`), the books' consensus price's implied chance (`price.implied`, the
median across US books, margin left in) when the price was seen within
WINDOW_H = 36 hours before kickoff and before it, and whether he scored.
A row with no price in that window is a no-price row.

Arms, fitted once on every 2026 priced row (weeks 1-18), by unpenalised
logistic regression on the outcome:
  MIX    logit p = a + b logit(ours) + c logit(price)        (3 numbers)
  PRICE  logit p = a' + b' logit(price)                       (2 numbers)
  OURS   our chance as logged
A no-price row is OURS in every arm (reported apart, never in the gate).
The fit is frozen to td_price_blend_fit.json with its time before 2027
week 1's first kickoff.

Test. 2027 regular season, weeks 1-18, priced rows only, scored once:
mean log loss per row. MIX ships only if it beats BOTH OURS and PRICE:
for each, the paired difference MIX minus that arm, with its standard
error clustered by game, has its upper bound mean + Z * SE below zero,
Z = 2.24 (a family of two, one-sided). Reported, never gating: top-3 hit
rate per arm, and the no-price rows' log loss.

If it ships, the app's TD chance becomes MIX and the "above the books"
list goes (it would only echo the books). If it fails, one line in the
README. PRICE alone is never shown as a pick.

Smallest detectable effect (G1-03, from --dry-run: MIX and PRICE fitted
in-sample on the 2026 priced rows graded by 2026-12-22 - 1139 rows, 61
games, weeks 12-15 - the standard error predicted from those predictions
alone, power_check.predicted_se, and scaled to the test's expected 272
games; 80% power at the one-sided Z = 2.24):
  MIX minus OURS   0.00526 log loss a row (predicted SE 0.00171)
  MIX minus PRICE  0.00172 log loss a row (predicted SE 0.00056)
The typical past effect of the kind "NFL touchdown log loss"
(scripts/registered/registry.json) is 0.00036: underpowered: a fail is
not evidence of no effect. (That kind's past effects are model inputs on
every listed player; a market blend may move more, which is why the test
is still run.)
PLAN>>
"""
import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
ROOT = ENGINE.parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ROOT / "scripts"))

PLAN_START, PLAN_END = "<<PLAN", "PLAN>>"
PLAN_FILE = HERE / "td_price_blend_plan.sha256"
FIT_FILE = HERE / "td_price_blend_fit.json"
OUT = HERE / "td_price_blend.json"
LOG = ENGINE.parent / "data" / "prediction_history.json"
WINDOW_H = 36
Z = 2.24
FIT_SEASON, TEST_SEASON = 2026, 2027
TEST_GAMES = 272          # a 2027 regular season: 17 games a team, 32 teams
EPS = 1e-6


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def check_plan(path=PLAN_FILE):
    if not path.exists():
        raise SystemExit("the plan is not registered yet")
    stored = json.loads(path.read_text())
    if stored["sha256"] != plan_sha256():
        raise SystemExit(f"the registered plan has changed since {stored['registered_at']}")
    return stored


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def rows(log, season, weeks=range(1, 19)):
    """The plan's rows for one season: game_id, week, top3, ours, price
    (None when no price was seen in the window), scored."""
    out = []
    for gid, p in sorted((log.get("picks") or {}).items()):
        if int(p.get("season") or 0) != season or int(p.get("week") or 0) not in weeks:
            continue
        if p.get("game_type") not in (None, "REG") or not p.get("td_graded") or not p.get("kickoff"):
            continue
        kickoff = pd.Timestamp(p["kickoff"]).tz_localize(None) if pd.Timestamp(p["kickoff"]).tzinfo else pd.Timestamp(p["kickoff"])
        for side in ("home", "away"):
            top = p.get(f"{side}_td") or []
            top_ids = {t.get("gsis_id") for t in top}
            full = p.get(f"{side}_td_all") if p.get("td_all_graded") else None
            for t in (full if full is not None else top):
                if t.get("prob") is None or t.get("scored") is None:
                    continue
                price = t.get("price") or {}
                implied, seen = price.get("implied"), price.get("as_of")
                ok = False
                if implied is not None and seen:
                    s = pd.Timestamp(seen)
                    s = s.tz_localize(None) if s.tzinfo else s
                    ok = kickoff - pd.Timedelta(hours=WINDOW_H) <= s < kickoff
                out.append({"game_id": gid, "week": int(p["week"]), "top3": t.get("gsis_id") in top_ids,
                            "ours": float(t["prob"]), "price": float(implied) if ok else None,
                            "scored": bool(t["scored"])})
    return pd.DataFrame(out, columns=["game_id", "week", "top3", "ours", "price", "scored"])


def fit_logistic(x, y):
    """Unpenalised logistic regression: the coefficients (intercept first)."""
    from scipy.optimize import minimize
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in x])

    def nll(w):
        z = X @ w
        return float(np.sum(np.logaddexp(0, z) - y * z))

    def grad(w):
        return X.T @ (1 / (1 + np.exp(-(X @ w))) - y)
    w0 = np.zeros(X.shape[1])
    w0[1:] = 1.0 / max(1, X.shape[1] - 1)
    return minimize(nll, w0, jac=grad, method="BFGS").x.tolist()


def fit(priced):
    y = priced["scored"].astype(float)
    mix = fit_logistic([_logit(priced["ours"]), _logit(priced["price"])], y)
    price = fit_logistic([_logit(priced["price"])], y)
    return {"mix": mix, "price": price, "rows": int(len(priced)), "games": int(priced["game_id"].nunique())}


def predict(f, r):
    """MIX and PRICE chances for rows `r` (priced ones), from fit `f`."""
    a, b, c = f["mix"]
    a2, b2 = f["price"]
    lo, lp = _logit(r["ours"]), _logit(r["price"])
    return 1 / (1 + np.exp(-(a + b * lo + c * lp))), 1 / (1 + np.exp(-(a2 + b2 * lp)))


def loss(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def clustered(d, groups):
    """(mean, SE clustered by group) of per-row differences `d`."""
    d = np.asarray(d, float)
    m = d.mean()
    s = pd.Series(d - m).groupby(np.asarray(groups)).sum().to_numpy()
    return float(m), float(math.sqrt((s ** 2).sum()) / len(d))


def dry_run(log):
    """The plan's power line: MIX and PRICE fitted in-sample on the 2026
    priced rows on file, the SE of each gated difference predicted from the
    predictions alone (power_check.predicted_se, q = the price's own fitted
    chance), scaled from this many games to TEST_GAMES. No 2027 row."""
    import power_check as pc
    r = rows(log, FIT_SEASON)
    priced = r[r["price"].notna()].reset_index(drop=True)
    f = fit(priced)
    mix, price = predict(f, priced)
    q = price
    games = priced["game_id"].nunique()
    scale = math.sqrt(games / TEST_GAMES)
    out = {"rows": int(len(priced)), "games": int(games), "weeks": sorted(int(w) for w in priced["week"].unique()),
           "scaled_to_games": TEST_GAMES}
    for name, base in (("mix_vs_ours", priced["ours"].to_numpy()), ("mix_vs_price", price)):
        se = pc.predicted_se(base, mix, q, priced["game_id"].tolist()) * scale
        out[name] = {"predicted_se": se, "smallest_detectable": (Z + pc.POWER_Z) * se}
    return out


def score(log, f):
    r = rows(log, TEST_SEASON)
    priced = r[r["price"].notna()].reset_index(drop=True)
    unpriced = r[r["price"].isna()]
    mix, price = predict(f, priced)
    y = priced["scored"].to_numpy(float)
    l_mix, l_price, l_ours = loss(mix, y), loss(price, y), loss(priced["ours"], y)
    out = {"rows": int(len(priced)), "games": int(priced["game_id"].nunique()), "z": Z,
           "log_loss": {"mix": float(l_mix.mean()), "price": float(l_price.mean()), "ours": float(l_ours.mean())}}
    gate = {}
    for name, other in (("mix_minus_ours", l_ours), ("mix_minus_price", l_price)):
        m, se = clustered(l_mix - other, priced["game_id"])
        gate[name] = {"mean": m, "se_game": se, "upper": m + Z * se, "below_zero": m + Z * se < 0}
    out["gate"] = gate
    out["ships"] = all(g["below_zero"] for g in gate.values())
    top = priced[priced["top3"]]
    if len(top):
        tm, tp = predict(f, top)
        out["top3_report_only"] = {"rows": int(len(top)), "scored_rate": float(top["scored"].mean()),
                                   "ours": float(top["ours"].mean()), "mix": float(np.mean(tm)),
                                   "price": float(np.mean(tp))}
    out["no_price_report_only"] = {"rows": int(len(unpriced)),
                                   "log_loss_ours": float(loss(unpriced["ours"], unpriced["scored"]).mean())
                                   if len(unpriced) else None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("PLAN")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--fit", action="store_true")
    g.add_argument("--score", action="store_true")
    args = ap.parse_args(argv)
    log = json.loads(LOG.read_text())
    if args.dry_run:
        print(json.dumps(dry_run(log), indent=1))
        return 0
    registered = check_plan()
    if args.fit:
        if FIT_FILE.exists():
            raise SystemExit(f"{FIT_FILE.name} exists: the fit is frozen")
        r = rows(log, FIT_SEASON)
        if 18 not in set(r["week"]):
            raise SystemExit("2026 week 18 is not graded yet")
        f = fit(r[r["price"].notna()].reset_index(drop=True))
        f.update(fitted_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), plan_sha256=registered["sha256"])
        FIT_FILE.write_text(json.dumps(f, indent=1) + "\n")
        print(json.dumps(f, indent=1))
        return 0
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: the registered test runs once")
    f = json.loads(FIT_FILE.read_text())
    r = rows(log, TEST_SEASON)
    if 18 not in set(r["week"]):
        raise SystemExit("2027 week 18 is not graded yet")
    first = min(pd.Timestamp(p["kickoff"]) for p in log["picks"].values() if int(p.get("season") or 0) == TEST_SEASON)
    if pd.Timestamp(f["fitted_at"]) >= first:
        raise SystemExit("the fit was frozen after the first 2027 kickoff")
    out = score(log, f)
    out.update(plan_sha256=registered["sha256"], plan_registered_at=registered["registered_at"], plan=plan_text())
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
