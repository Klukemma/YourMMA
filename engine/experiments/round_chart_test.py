"""D1-11: a round chart that agrees with the finish bar - is it better than
what a chart can be judged against? One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file scored any chart
against how a fight ended.

  The question. A bout's view leads with "finish or distance" (the finish
  bar: predict_card's distilled finish student, calibrated). Beside it, a
  round-by-round chart comes from the 20,000-run simulator, which finishes
  55% of fights where the sport finishes 47% (fight_report.py). Two numbers
  for one thing that disagree mislead. The proposed chart: P(distance) =
  1 - the finish bar, and the finish chance split across rounds by a small
  walk-forward model per scheduled length. It agrees with the bar by
  construction. Is it a better chart?

  The comparator. The approval asks for the simulator's chart replayed
  point in time, else pooled round shares, saying so. The simulator cannot
  be replayed point in time: its league rates, judge noise and finish
  hazards were fitted on the whole archive (simulate.py), so a replay reads
  the results it is scored on. The PRIMARY comparator is therefore the
  POOLED chart: for a k-round bout in year Y, the shares of {round 1, ...,
  round k, distance} among k-round bouts before Y. The simulator's chart
  (point-in-time rates, whole-archive constants, so flattered) is reported
  beside it and is never a reason to pass.

  The fights. Archive bouts (feature_frame's frame, valid rows with a
  three-way method: KO/TKO, submission, decision) dated 2016-01-01 on,
  scheduled for 3 or 5 rounds (total_rounds), the outcome: finished in
  round r (finish_round, 1 <= r <= k) or the distance (a decision). A
  finish whose round is outside 1..k gives no row.

  The proposed chart, walk-forward by year Y (2016 on), every piece fitted
  on bouts dated before 1 January Y, as predict_card builds it:
    1. the three-class rows before Y in date order, the first 90% the fit
       window and the last 10% the calibration window; a StandardScaler on
       the fit window's feature matrix (feature_frame's feature_cols).
    2. the student: finish_distil.fit on the fit window's scaled rows, its
       targets the market's P(finish) from data/method_odds.csv
       (finish_distil.load_targets, the fight keyed by both names and the
       date, as predict_card keys it). No outcome is read.
    3. the calibrator: method_calibration.fit_calibrator of the student on
       the calibration window against whether each fight was finished.
    4. f = the calibrator applied to the student, for each bout of Y:
       the finish bar's replay. (predict_card's cage-control step, which
       lowers P(finish) for grinders afterwards, is not replayed: stated
       here, the same for the proposed chart's every year.)
    5. the split: per k in (3, 5), a multinomial logistic regression
       (sklearn, C 1.0, lbfgs) of the finishing round on logit(s), s the
       student's raw prediction (which never saw an outcome), fitted on the
       finished k-round bouts before Y. Fewer than 30 such bouts, or a round
       with none: that year's k uses the pooled finish-round shares.
    chart = (f x P(round 1 | finish), ..., f x P(round k | finish), 1 - f).

  The measure. The ranked probability score over the k + 1 ordered
  outcomes: RPS = sum over j = 1..k of (cumulative forecast to j -
  cumulative outcome to j) squared, divided by k. Per bout d = RPS of the
  proposed chart minus RPS of the pooled chart. The mean of d over the
  bouts, its interval the event bootstrap (model_compare.bootstrap_interval,
  4,000 draws, seed 0, alpha 0.05; an event is its name and date).

  The rule. PASS only if the upper end is below 0.
    PASS  the card's round chart becomes the proposed chart (beside the
          finish bar, with its distance share), and the simulation panel
          keeps its own method split and drops its round chart.
    FAIL  nothing changes; the result is recorded.
  In either case the simulation caveat's numbers (its finish share against
  the sport's) are read from this result's secondary numbers instead of
  being typed: the caveat itself stays.

  Secondary, reported and never a reason to pass: the simulator's chart on
  the bouts it can simulate (both corners with fight_report's minimum prior
  bouts and at most half the rates assumed; 2,000 runs each, seed the
  bout's index), with the proposed and pooled charts on the same bouts, and
  the simulator's finish share against the real one there; d by year and by
  k; the finish bar's own log loss and the pooled finish share's.

  Smallest detectable effect (G1-03: --dry-run makes the proposed and the
  pooled charts on the judged bouts and scores neither. scripts/
  power_check.py's predicted_se is for log loss, not RPS; so the dry run
  predicts the RPS difference's standard error the same way: draws of the
  outcome from the proposed chart itself (the outcome chance - no market
  prices rounds), 200 draws, events as clusters):
    0.00381 RPS per bout (predicted SE 0.00136) on 5,427 bouts in 459
    events. For scale, the mean |proposed - pooled| P(distance) is 0.118.
    The simulator secondary runs on the bouts it can simulate (about two
    in three, 2,000 runs each, about 0.12 s a bout).
  No past effect of the kind "UFC round chart RPS" exists in scripts/
  registered/registry.json: no yardstick.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into round_chart_test_plan.sha256 at
  registration, and main() refuses to run if any has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in round_chart_test_plan.sha256 and main() refuses
to run if it moves.

  Run once, 2026-12-23, AT THE REGISTRATION COMMIT 662b00b (a separate
  checkout of it): between registration and the run, feature_frame.py
  changed (D1-16 took two columns out of feature_cols_winner, which this
  test does not read - it reads the full feature matrix), so its hash no
  longer matched in the working tree and main() refused, as it should.
  Every input at 662b00b matched the registered hashes. 664 s. Result in
  round_chart_test.json, rows in round_chart_test_rows.csv.gz.
  PASS. 5,427 bouts in 459 events, 2016-2026. RPS: proposed 0.2190, pooled
  0.2291; d -0.0101, interval -0.0131 to -0.0071. Better in every year
  (-0.0018 in 2017 to -0.0176 in 2025), and for 3-round (-0.0095, 4,898
  bouts) and 5-round bouts (-0.0165, 529).
  Secondary, and worth reading:
  * The simulator's chart, on the 4,294 bouts it could simulate (its
    constants fitted on the whole archive, so flattered), scored RPS
    0.2147 against the proposed chart's 0.2161 there: proposed minus
    simulator +0.0014, interval -0.0008 to +0.0037 - no measurable
    difference either way. It finished 52.1% of those bouts where 49.5%
    were finished. The proposed chart ships by the plan's rule, and the
    reason is agreement with the finish bar, not a measured gain over the
    simulator.
  * The replayed finish bar itself (student + isotonic, without the cage-
    control step) scored log loss 0.718 on finish-or-distance, WORSE than
    the pooled finish share's 0.695, while its mean (50.4%) matched the
    real share (50.5%). The RPS gain comes with confident misses the log
    loss punishes. This is not what this test judged, but the finish bar
    is the app's lead method number: D1-13's live grade of p_finish will
    show whether the live bar does the same.

    python engine/experiments/round_chart_test.py [--dry-run | --register]
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE.parent / "scripts"))

PLAN_FILE = Path(__file__).with_name("round_chart_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
ROWS_OUT = Path(__file__).with_name("round_chart_test_rows.csv.gz")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
ARCHIVE = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
METHOD_ODDS = ENGINE / "data" / "method_odds.csv"
INPUTS = {"archive": ARCHIVE, "method_odds": METHOD_ODDS, "finish_distil": ENGINE / "finish_distil.py",
          "method_calibration": ENGINE / "method_calibration.py", "feature_frame": ENGINE / "feature_frame.py"}
FIRST_YEAR = 2016
CLASSES = ("KO/TKO", "Submission", "Decision")
MIN_SPLIT = 30
SIM_RUNS = 2000


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in INPUTS.items()}


def check_plan(path=None, register=False):
    path = Path(path or PLAN_FILE)
    current, inputs = plan_sha256(), input_hashes()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}")
        moved = [k for k, v in stored["inputs"].items() if inputs.get(k) != v]
        if moved:
            raise SystemExit(f"input files moved since registration: {moved}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of round_chart_test plan_text() and of its input files, written before "
                      "the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- pieces

def rps(chart, outcome):
    """Ranked probability score of one chart (k + 1 ordered chances) and
    the index of what happened."""
    chart = np.asarray(chart, float)
    k = len(chart) - 1
    obs = np.zeros(k + 1)
    obs[int(outcome)] = 1.0
    return float(((np.cumsum(chart)[:k] - np.cumsum(obs)[:k]) ** 2).sum() / k)


def outcome_index(method, finish_round, k):
    """0..k-1 for a finish in round 1..k, k for the distance, None else."""
    if method == "Decision":
        return k
    try:
        r = int(finish_round)
    except (TypeError, ValueError):
        return None
    return r - 1 if 1 <= r <= k else None


def pooled_chart(outcomes, k):
    """Shares of {round 1..k, distance} among earlier k-round bouts."""
    counts = np.bincount(np.asarray(outcomes, int), minlength=k + 1).astype(float)
    return counts / counts.sum() if counts.sum() else np.full(k + 1, 1.0 / (k + 1))


def split_model(logit_s, rounds, k):
    """P(round | finish) as a function of logit(s): a fitted multinomial, or
    the pooled finish-round shares when there is too little to fit."""
    from sklearn.linear_model import LogisticRegression
    rounds = np.asarray(rounds, int)
    counts = np.bincount(rounds, minlength=k).astype(float)
    if len(rounds) < MIN_SPLIT or (counts == 0).any():
        shares = counts / counts.sum() if counts.sum() else np.full(k, 1.0 / k)
        return lambda x: np.tile(shares, (len(np.atleast_1d(x)), 1))
    m = LogisticRegression(C=1.0, max_iter=2000)
    m.fit(np.asarray(logit_s, float).reshape(-1, 1), rounds)
    return lambda x: m.predict_proba(np.asarray(x, float).reshape(-1, 1))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- the replay

def frame():
    import feature_frame
    raw = pd.read_csv(ARCHIVE, low_memory=False)
    with contextlib.redirect_stdout(io.StringIO()):
        built = feature_frame.build(raw)
    ufc = built["ufc"]
    keep = (ufc["target_win"].notna() & ufc["target_method"].isin(CLASSES)).to_numpy()
    ufc = ufc.loc[keep].reset_index(drop=True).copy()
    X = built["X"].loc[keep].reset_index(drop=True).astype(float)
    ufc["date"] = pd.to_datetime(ufc["date"])
    order = np.argsort(ufc["date"].to_numpy(), kind="stable")
    ufc, X = ufc.iloc[order].reset_index(drop=True), X.iloc[order].reset_index(drop=True)
    ufc["k"] = pd.to_numeric(ufc["total_rounds"], errors="coerce")
    ufc["outcome"] = [outcome_index(m, r, int(k)) if k in (3, 5) else None
                      for m, r, k in zip(ufc["target_method"], ufc["finish_round"], ufc["k"].fillna(0))]
    return ufc, X


def targets(ufc):
    import finish_distil as fd
    from name_resolution import norm_name

    def key(red, blue, date):
        return tuple(sorted((norm_name(red), norm_name(blue)))) + (pd.Timestamp(date).date(),)

    got = fd.load_targets(METHOD_ODDS, key)
    return np.array([got.get(key(r, b, d), np.nan) for r, b, d in zip(ufc["r_name"], ufc["b_name"], ufc["date"])],
                    float)


def charts(ufc, X, market):
    """One row per judged bout: the proposed and pooled charts (and the
    outcome, which only judge() reads)."""
    import finish_distil as fd
    import method_calibration as mcal
    from sklearn.preprocessing import StandardScaler
    years = ufc["date"].dt.year.to_numpy()
    finished = (ufc["target_method"] != "Decision").to_numpy()
    Xn = X.to_numpy()
    out = []
    for year in range(FIRST_YEAR, int(years.max()) + 1):
        before = np.flatnonzero(years < year)
        test = np.flatnonzero((years == year) & ufc["outcome"].notna().to_numpy())
        if not len(test):
            continue
        end = int(len(before) * 0.90)
        fit_i, cal_i = before[:end], before[end:]
        scaler = StandardScaler().fit(Xn[fit_i])
        tgt = np.full(len(fit_i), np.nan)
        tgt[:] = market[fit_i]
        student = fd.fit(scaler.transform(Xn[fit_i]), tgt)
        if student is None:
            raise RuntimeError(f"{year}: too few market prices to fit the student")
        cal = mcal.fit_calibrator(fd.predict(student, scaler.transform(Xn[cal_i])), finished[cal_i].astype(float))
        s_test = fd.predict(student, scaler.transform(Xn[test]))
        f_test = mcal.apply_calibrator(cal, s_test) if cal is not None else s_test
        s_before = fd.predict(student, scaler.transform(Xn[before]))
        for k in (3, 5):
            prior = before[(ufc["k"].to_numpy()[before] == k) & ufc["outcome"].notna().to_numpy()[before]]
            prior_out = ufc["outcome"].to_numpy()[prior].astype(int)
            pooled = pooled_chart(prior_out, k)
            fin = prior[prior_out < k]
            pos = np.searchsorted(before, fin)
            split = split_model(_logit(s_before[pos]), ufc["outcome"].to_numpy()[fin].astype(int), k)
            mine = np.flatnonzero(ufc["k"].to_numpy()[test] == k)
            if not len(mine):
                continue
            shares = split(_logit(s_test[mine]))
            for j, i in enumerate(test[mine]):
                f = float(f_test[mine[j]])
                proposed = np.append(f * shares[j], 1.0 - f)
                row = ufc.iloc[i]
                out.append({"fight_id": row.get("fight_id"), "date": row["date"].date().isoformat(), "year": int(year),
                            "k": k, "event": f"{row.get('event_name', '')}|{row['date'].date().isoformat()}",
                            "f": f, "s": float(s_test[mine[j]]),
                            "proposed": json.dumps([round(float(v), 6) for v in proposed]),
                            "pooled": json.dumps([round(float(v), 6) for v in pooled]),
                            "outcome": int(row["outcome"]), "index": int(i)})
    return pd.DataFrame(out)


def simulator_chart(row, k, seed):
    """The simulator's chart for one archive row (point-in-time rates,
    whole-archive constants), or None where the card would show none."""
    import fight_report as fr
    red = {c[2:]: row[c] for c in row.index if c.startswith("r_")}
    blue = {c[2:]: row[c] for c in row.index if c.startswith("b_")}
    with contextlib.redirect_stdout(io.StringIO()):
        d = fr.simulate_matchup(red, blue, rounds=k, n_sims=SIM_RUNS, seed=seed)
    if d is None:
        return None
    s = fr.summarise(d, "r", "b")
    rounds = list(s.get("finish_by_round") or [])
    if len(rounds) != k:
        return None
    return np.append(np.asarray(rounds, float), 1.0 - float(np.sum(rounds)))


# ---------------------------------------------------------------- scoring

def dry_run(t):
    rng = np.random.default_rng(0)
    P = [np.asarray(json.loads(v)) for v in t["proposed"]]
    Q = [np.asarray(json.loads(v)) for v in t["pooled"]]
    events = t["event"].to_numpy()
    ses = []
    for _ in range(200):
        d = np.empty(len(P))
        for i, (p, q) in enumerate(zip(P, Q)):
            o = rng.choice(len(p), p=p / p.sum())
            d[i] = rps(p, o) - rps(q, o)
        g = pd.Series(d - d.mean()).groupby(events).sum().to_numpy()
        G = len(g)
        ses.append(math.sqrt((g ** 2).sum() * G / (G - 1)) / len(d))
    se = float(np.mean(ses))
    gap = float(np.mean([abs(p[-1] - q[-1]) for p, q in zip(P, Q)]))
    return {"bouts": int(len(t)), "events": int(t["event"].nunique()), "predicted_se": se,
            "smallest_detectable": (1.959964 + 0.841621) * se, "mean_abs_distance_gap": gap}


def judge(t, ufc):
    from experiments import model_compare as mc
    P = [np.asarray(json.loads(v)) for v in t["proposed"]]
    Q = [np.asarray(json.loads(v)) for v in t["pooled"]]
    o = t["outcome"].to_numpy()
    rp = np.array([rps(p, x) for p, x in zip(P, o)])
    rq = np.array([rps(q, x) for q, x in zip(Q, o)])
    d = rp - rq
    lo, hi = mc.bootstrap_interval(d, t["event"].to_numpy(), 0.05, draws=4000, seed=0)
    out = {"bouts": int(len(t)), "events": int(t["event"].nunique()), "rps_proposed": float(rp.mean()),
           "rps_pooled": float(rq.mean()), "mean_d": float(d.mean()), "lo": float(lo), "hi": float(hi)}
    out["pass"] = bool(hi < 0)
    out["by_year"] = {int(y): float(d[t["year"].to_numpy() == y].mean()) for y in sorted(t["year"].unique())}
    out["by_k"] = {int(k): {"bouts": int((t["k"] == k).sum()), "mean_d": float(d[t["k"].to_numpy() == k].mean())}
                   for k in (3, 5)}
    dist = (o == t["k"].to_numpy())
    f = t["f"].to_numpy()
    pooled_fin = np.array([1.0 - q[-1] for q in Q])
    ll = lambda p, y: float(-(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))).mean())  # noqa: E731
    out["finish_bar"] = {"log_loss": ll(f, ~dist), "pooled_log_loss": ll(pooled_fin, ~dist),
                         "mean_f": float(f.mean()), "finished": float((~dist).mean())}
    # The simulator, on the bouts it can simulate.
    sims, rs = [], []
    for row_i, idx in enumerate(t["index"].to_numpy()):
        c = simulator_chart(ufc.iloc[idx], int(t["k"].iloc[row_i]), seed=int(idx))
        if c is not None:
            sims.append(row_i)
            rs.append(rps(c, o[row_i]))
            t.at[t.index[row_i], "simulator"] = json.dumps([round(float(v), 6) for v in c])
    sims = np.array(sims, int)
    if len(sims):
        S = [np.asarray(json.loads(t["simulator"].iloc[i])) for i in sims]
        lo_s, hi_s = mc.bootstrap_interval(rp[sims] - np.array(rs), t["event"].to_numpy()[sims], 0.05,
                                           draws=4000, seed=0)
        out["simulator"] = {"bouts": int(len(sims)), "rps_simulator": float(np.mean(rs)),
                            "rps_proposed": float(rp[sims].mean()), "rps_pooled": float(rq[sims].mean()),
                            "proposed_minus_simulator": float((rp[sims] - np.array(rs)).mean()),
                            "lo": float(lo_s), "hi": float(hi_s),
                            "finish_share_simulated": float(np.mean([1.0 - c[-1] for c in S])),
                            "finish_share_actual": float((~dist[sims]).mean())}
    out["registry"] = [{"arm": "proposed minus pooled", "kind": "UFC round chart RPS", "n": out["bouts"],
                        "effect": out["mean_d"], "lo": out["lo"], "hi": out["hi"], "alpha": 0.05,
                        "se": (out["hi"] - out["lo"]) / (2 * 1.959964), "better": "lower"}]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="both charts made, neither scored")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    t0 = time.time()
    if not a.dry_run:
        stored = check_plan()
        if OUT.exists():
            raise SystemExit(f"{OUT.name} exists: this test runs once")
    ufc, X = frame()
    t = charts(ufc, X, targets(ufc))
    if a.dry_run:
        print(json.dumps(dry_run(t), indent=1))
        return
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    t["simulator"] = None
    result.update(judge(t, ufc))
    result["verdict"] = "PASS" if result["pass"] else "FAIL"
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    t.to_csv(ROWS_OUT, index=False, float_format="%.6f")
    print(result["verdict"], round(result["mean_d"], 5), round(result["lo"], 5), round(result["hi"], 5))


if __name__ == "__main__":
    main()
