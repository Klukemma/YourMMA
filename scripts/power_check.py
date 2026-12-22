"""G1-03: how uncertain will a test be, before any outcome is read?

predicted_se(p0, p1, q, events) predicts the standard error of a paired
log-loss difference (arm minus baseline) from the predictions alone: how far
the arm moves each chance, the outcome chance q (the market's where there is
one), and the events the rows belong to - the plan in
scripts/registered/power_prediction_plan.md (sha256 beside it). It reads no
outcome, so a plan can run it on a dry run of its arm and state its smallest
detectable effect before the test.

    python scripts/power_check.py --once     the registered check, run once:
                                             writes scripts/registered/power_prediction.json
    python scripts/power_check.py --rows F --arm COL --alpha A --kind K
        a new plan's line: the predicted SE and smallest detectable effect of
        arm COL against p_baseline in the dry-run file F (event, p_market,
        p_baseline, COL; no outcome needed), beside kind K's yardstick in
        scripts/registered/registry.json
"""
import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "scripts" / "registered"
PLAN = REG / "power_prediction_plan.md"
OUT = REG / "power_prediction.json"
EXP = ROOT / "engine" / "experiments"
EPS = 1e-12
POWER_Z = NormalDist().inv_cdf(0.8)        # 0.8416: 80% power
WITHIN = 0.25


def _clip(p):
    return min(max(float(p), EPS), 1 - EPS)


def predicted_se(p0, p1, q, events):
    """The predicted standard error of mean(loss(p1) - loss(p0)), rows
    resampled by event. p0, p1, q, events: equal-length sequences."""
    n = len(p0)
    ed, var, by = [], [], {}
    for a, b, o, g in zip(p0, p1, q, events):
        a, b, o = _clip(a), _clip(b), _clip(o)
        d1, d0 = math.log(a / b), math.log((1 - a) / (1 - b))
        ed.append(o * d1 + (1 - o) * d0)
        var.append(o * (1 - o) * (d1 - d0) ** 2)
    mean = sum(ed) / n
    for e, v, g in zip(ed, var, events):
        s = by.setdefault(g, [0.0, 0.0])
        s[0] += v
        s[1] += e - mean
    return math.sqrt(sum(v + c * c for v, c in by.values())) / n


def mde(se, alpha):
    """The smallest effect a test at `alpha` (two-sided) sees 80% of the time."""
    return (NormalDist().inv_cdf(1 - alpha / 2) + POWER_Z) * se


def observed_se(delta, alpha):
    """A past test's own uncertainty: its event-bootstrap interval's width."""
    z = NormalDist().inv_cdf(1 - alpha / 2)
    return (delta["event_high"] - delta["event_low"]) / (2 * z)


def _predict(rows_file, arm):
    import pandas as pd
    cols = ["event", "p_market", "p_baseline", arm]        # never "y"
    t = pd.read_csv(rows_file, usecols=cols)
    q = t["p_market"].where(t["p_market"].notna(), t["p_baseline"])
    return predicted_se(t["p_baseline"].tolist(), t[arm].tolist(), q.tolist(), t["event"].tolist()), len(t)


# (label, rows file, arm column, result file, path to its model-only result)
ARMS = [
    ("candidate_home_test A6", "candidate_home_test_rows.csv.gz", "p_A6", "candidate_home_test.json", ("result", "model")),
    ("candidate_features A1", "candidate_features_rows.csv.gz", "p_A1", "candidate_features.json", ("results", "A1", "model")),
    ("candidate_features A2", "candidate_features_rows.csv.gz", "p_A2", "candidate_features.json", ("results", "A2", "model")),
    ("candidate_features A3", "candidate_features_rows.csv.gz", "p_A3", "candidate_features.json", ("results", "A3", "model")),
    ("candidate_features A4", "candidate_features_rows.csv.gz", "p_A4", "candidate_features.json", ("results", "A4", "model")),
    ("candidate_features ALL", "candidate_features_rows.csv.gz", "p_ALL", "candidate_features.json", ("results", "ALL", "model")),
    ("candidate_debut_test A5", "candidate_debut_test_rows.csv.gz", "p_A5", "candidate_debut_test.json", ("result", "model")),
]


def run_once():
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    registered = json.loads(PLAN.with_suffix(".sha256").read_text())
    if registered["sha256"] != plan_sha:
        raise SystemExit("the plan changed after it was registered")
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: the registered check runs once")
    rows = []
    for label, rows_file, arm, result_file, path in ARMS:
        pred, n = _predict(EXP / rows_file, arm)
        res = json.loads((EXP / result_file).read_text())
        for k in path:
            res = res[k]
        obs = observed_se(res["delta"]["log_loss"], res["alpha"])
        rows.append({"arm": label, "rows": n, "alpha": res["alpha"], "predicted_se": pred, "observed_se": obs,
                     "ratio": pred / obs, "within": abs(pred / obs - 1) <= WITHIN,
                     "predicted_mde": mde(pred, res["alpha"])})
    primary = rows[0]
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "plan_sha256": plan_sha,
           "plan_registered_at": registered["registered_at"], "within": WITHIN,
           "primary": primary["arm"], "pass": primary["within"], "arms": rows,
           "seen_before": "the author had seen every past result checked here (the plan says so); "
                          "the predictor reads no outcome column"}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    return out


def plan_line(rows_file, arm, alpha, kind, registry=REG / "registry.json"):
    """The sentence a new plan carries, written before its test runs."""
    se, n = _predict(rows_file, arm)
    m = mde(se, alpha)
    k = (json.loads(Path(registry).read_text())["kinds"]).get(kind) or {}
    yard = k.get("yardstick")
    line = (f"Smallest detectable effect: {m:.5f} log loss (80% power at alpha {alpha:.4g}, "
            f"predicted SE {se:.5f} over {n} rows, scripts/power_check.py).")
    if yard is None:
        return line + f" No yardstick for '{kind}': {k.get('reason', 'not in the registry')}."
    if m > yard:
        return line + (f" The typical past effect of this kind is {yard:.5f}: "
                       "underpowered: a fail is not evidence of no effect.")
    return line + f" The typical past effect of this kind is {yard:.5f}: this test can see it."


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="run the registered check (once)")
    ap.add_argument("--rows")
    ap.add_argument("--arm")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--kind", default="UFC win log loss, model alone")
    args = ap.parse_args(argv)
    if args.rows and args.arm:
        print(plan_line(args.rows, args.arm, args.alpha, args.kind))
        return 0
    if not args.once:
        ap.print_help()
        return 0
    out = run_once()
    for r in out["arms"]:
        print(f"{r['arm']:26s} predicted {r['predicted_se']:.5f}  observed {r['observed_se']:.5f}  "
              f"ratio {r['ratio']:.2f}  {'within' if r['within'] else 'outside'} {WITHIN:.0%}")
    print(f"primary ({out['primary']}): {'PASS' if out['pass'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
