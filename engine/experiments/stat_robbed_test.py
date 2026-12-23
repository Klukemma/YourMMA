"""D1-15: do "stat-robbed" and "stat-lucky" decisions leave the next price
wrong? One pre-registered test, run once, in two steps.

PRE-REGISTERED PLAN - written 2026-12-23, before this file read the result
of any fight it judges.

  The question. Records, ratings and casual bettors read a decision's
  result, not the fight. A fighter who lost a decision while winning most
  rounds on the statistics - "robbed" - may go into the next fight priced
  too long, and one who won while losing most rounds - "lucky" - too short.

  The round rule, fixed here (data/ufc_rounds.csv.gz, one row per round,
  joined to the archive by fight_id): a round goes to the corner with more
  knockdowns; if equal, more significant strikes landed; if equal, more
  control time (r_ctrl, b_ctrl as m:ss); if equal on all three, or any of
  them is missing, nobody. A fight's score is the rounds the red corner won
  minus the rounds the blue corner won.

  The flags. An archive bout (data/UFC_with_mmr_rebuilt_dedup.csv) that
  went to a decision (its method names a decision: unanimous, split,
  majority, U-DEC, S-DEC, M-DEC) with a winner in its corners, and a round
  score: the loser is ROBBED if the score favours the loser, the winner
  LUCKY if it favours the loser. Each such fighter's NEXT archive bout (by
  the archive's own name, the first dated after) carries their flag: +1
  robbed, -1 lucky. Everything a flag reads happened before that bout.

  The population. residual_harness's frame (its walk-forward predictions,
  2015 on, every fight with p_model, p_market and p_blend; priced fights
  only) in its two-sided form (sides(): one row per fighter per fight).
  A side is marked when its fighter's flag is +1 or -1 for that fight
  (matched by the two normalised names and the date).

  STEP 1, before any judged result is read: count the marked sides. Fewer
  than 800: the test STOPS there, and the result says so.

  STEP 2, only if step 1 passes: the residual of each side, won minus
  the arm's chance, adjusted as residual_harness.measure adjusts it (minus
  the mean residual of unmarked sides in the same chance decile and the
  same age-gap band; a marked side with no such cell is left out and the
  share kept is reported), then MULTIPLIED BY THE FLAG - one pooled, signed
  population: a positive mean means robbed fighters beat the price and
  lucky ones fall short of it. Two arms, a family of 2: the market alone
  (p_market) and the blend (p_blend). Each arm's interval: the wider of the
  event and the fighter bootstrap (residual_harness._interval, 5,000
  draws, seed 0), alpha 0.05 / 2.

  The rule. PASS if the market-alone arm's interval lies wholly above 0
  (the next price is too long on robbed fighters and too short on lucky
  ones). A pass earns only a feature test of its own; nothing shown
  changes. Wholly below 0 is reported as the opposite effect and is not a
  pass. Otherwise: FAIL, recorded.

  Secondary, reported and never a reason to pass: robbed and lucky apart;
  the blend arm's reading; the raw (unadjusted) signed residuals.

  Smallest detectable effect (G1-03: --dry-run counts and computes the
  spread the intervals will have from the arms' chances alone - each side's
  outcome drawn from its market chance, 500 draws, events as clusters -
  without reading a result), run 2026-12-23: 863 marked sides (382
  robbed, 481 lucky) - step 1 would pass; predicted SE 0.0159 of a win,
  so the smallest effect this test can see at 80% power is 0.049 (about
  five points of win chance). No registered UFC test has measured a
  residual of this kind before, so there is no typical effect to set it
  against; a fail is not evidence that a smaller effect is absent. (The
  dry run's count read 16 settled fights the card engine had flushed into
  data/odds.csv on import; the run itself turns that flush off - below -
  and reads data/odds.csv as hashed.)

  Importing the card engine (residual_harness does) must not write: for
  the run its pick log and app files go to a scratch folder, and its
  odds-cache flush and save are turned off, so data/odds.csv and
  data/odds_cache.json are read as hashed and left as they are.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into stat_robbed_test_plan.sha256 at
  registration, and main() refuses to run if any has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in stat_robbed_test_plan.sha256 and main() refuses
to run if it moves.

  Registered 2026-12-23 at 7efb191; run once the same day, 349 s. Result in
  stat_robbed_test.json (no rows file: the plan names none).
  Step 1 passed: 845 flagged decisions, 862 marked sides (381 robbed, 481
  lucky), over the 800 floor.
  Step 2 - FAIL. Signed, band-adjusted residual (positive = robbed
  fighters beat their next price and lucky ones fell short of it), the
  wider of the event and fighter intervals at alpha 0.025:
    market alone  -0.0062  [-0.0423, +0.0290]   (861 sides; 1 had no cell)
    blend         -0.0083  [-0.0439, +0.0265]   (862 sides)
  Secondary: robbed fighters alone -0.0196 [-0.0762, +0.0330] (380) - if
  anything they did a little WORSE than the next price, the opposite of
  the idea; lucky fighters alone +0.0035 [-0.0435, +0.0512] (481). Raw
  (unadjusted) means: -0.0076 market, -0.0084 blend.
  Reading: no sign that the next price misreads a decision the statistics
  disagreed with; the market seems to read the fight, not only the result.
  The test could see an effect of about five points of win chance and no
  smaller (0.049 predicted; the intervals came out a little wider), so a
  small mispricing is not ruled out - but the point estimate points the
  wrong way. No feature test follows; nothing shown changes.

    python engine/experiments/stat_robbed_test.py [--dry-run | --register]
"""
import argparse
import hashlib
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

PLAN_FILE = Path(__file__).with_name("stat_robbed_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
ARCHIVE = ENGINE / "data" / "UFC_with_mmr_rebuilt_dedup.csv"
ROUNDS = ENGINE / "data" / "ufc_rounds.csv.gz"
ODDS = ENGINE / "data" / "odds.csv"
INPUTS = {"archive": ARCHIVE, "rounds": ROUNDS, "odds": ODDS,
          "residual_harness": ENGINE / "experiments" / "residual_harness.py"}
MIN_MARKED = 800
FAMILY = 2
DECISION_WORDS = ("decision", "u-dec", "s-dec", "m-dec")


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
              "note": "sha256 of stat_robbed_test plan_text() and of its input files, written before "
                      "the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the flags

def _seconds(v):
    try:
        m, s = str(v).split(":")
        return int(m) * 60 + int(s)
    except (ValueError, TypeError):
        return np.nan


def round_winner(row):
    """+1 red, -1 blue, 0 nobody - knockdowns, then significant strikes,
    then control time."""
    for a, b in ((row["r_kd"], row["b_kd"]), (row["r_sig_landed"], row["b_sig_landed"]),
                 (_seconds(row["r_ctrl"]), _seconds(row["b_ctrl"]))):
        if pd.isna(a) or pd.isna(b):
            return 0
        if a != b:
            return 1 if a > b else -1
    return 0


def scores(rounds):
    """{fight_id: red rounds won minus blue rounds won}."""
    w = rounds.apply(round_winner, axis=1)
    return w.groupby(rounds["fight_id"]).sum().astype(int).to_dict()


def flags(archive, score):
    """[(fighter, date of the flagged decision, +1 robbed / -1 lucky)]."""
    out = []
    for row in archive.itertuples():
        method = str(row.method or "").lower()
        if not any(w in method for w in DECISION_WORDS) or row.winner not in (row.r_name, row.b_name):
            continue
        s = score.get(row.fight_id)
        if s is None or s == 0:
            continue
        red_won = row.winner == row.r_name
        favoured_red = s > 0
        if favoured_red != red_won:
            loser, winner = (row.r_name, row.b_name) if not red_won else (row.b_name, row.r_name)
            out.append((loser, row.date, 1))
            out.append((winner, row.date, -1))
    return out


def next_bouts(archive, flagged):
    """{(normalised fighter, date of the next bout): flag}."""
    from name_resolution import norm_name
    bouts = {}
    for row in archive.itertuples():
        for name in (row.r_name, row.b_name):
            bouts.setdefault(name, []).append(row.date)
    out = {}
    for name, when, flag in flagged:
        later = [d for d in bouts.get(name, []) if d > when]
        if later:
            out[(norm_name(name), min(later).date())] = flag
    return out


def marked_sides(rows, nxt):
    """Flag per side row (0 when unmarked)."""
    return np.array([nxt.get((f, pd.Timestamp(d).date()), 0) for f, d in zip(rows["fighter"], rows["date"])])


def load():
    archive = pd.read_csv(ARCHIVE, low_memory=False)
    archive["date"] = pd.to_datetime(archive["date"])
    score = scores(pd.read_csv(ROUNDS))
    return archive, flags(archive, score)


def harness_rows():
    # residual_harness imports predict_card, which runs the card: its pick
    # log and app files go to a scratch folder, never the repository's.
    import os
    import tempfile
    scratch = Path(tempfile.mkdtemp(prefix="stat_robbed_"))
    os.environ["PREDICTIONS_LOG"] = str(scratch / "prediction_history.json")
    os.environ["APP_DATA_DIR"] = str(scratch / "app")
    import odds_cache
    odds_cache.flush_settled = lambda *a, **k: 0      # never grow data/odds.csv
    odds_cache.save = lambda *a, **k: None            # nor rewrite the cache
    from experiments import residual_harness as rh
    frame = rh.predictions()
    rows = rh.sides(frame)
    rows["p_market"] = np.where(rows["side"] == "red", frame.loc[rows["fight"], "p_market"].to_numpy(),
                                1.0 - frame.loc[rows["fight"], "p_market"].to_numpy())
    rows["p_market_band"] = np.minimum((rows["p_market"] * 10).astype(int), 9)
    return rows


# ---------------------------------------------------------------- step 2

def signed(rows, flag, column):
    """Adjusted residuals times the flag on marked rows, with their events
    and fighters (residual_harness.measure's adjustment)."""
    marked = flag != 0
    resid = rows["won"] - rows[column]
    base = resid[~marked].groupby([rows[f"{column}_band"][~marked], rows["age_band"][~marked]]).mean()
    keys = list(zip(rows.loc[marked, f"{column}_band"], rows.loc[marked, "age_band"]))
    expected = np.array([base.get(k, np.nan) for k in keys])
    ok = ~np.isnan(expected)
    adj = (resid[marked].to_numpy() - expected)[ok] * flag[marked][ok]
    return adj, rows.loc[marked, "event"].to_numpy()[ok], rows.loc[marked, "fighter"].to_numpy()[ok], \
        float(ok.mean()), (resid[marked].to_numpy() * flag[marked])


def arm(rows, flag, column):
    from experiments import residual_harness as rh
    adj, events, fighters, kept, raw = signed(rows, flag, column)
    alpha = 0.05 / FAMILY
    e = rh._interval(adj, events, alpha)
    f = rh._interval(adj, fighters, alpha)
    return {"n": int(len(adj)), "kept": kept, "mean": float(adj.mean()), "raw_mean": float(raw.mean()),
            "low": float(min(e[0], f[0])), "high": float(max(e[1], f[1])), "event": e, "fighter": f}


def dry_run(rows, flag, draws=500, seed=0):
    """The market arm's SE with outcomes drawn from the market's chance."""
    rng = np.random.default_rng(seed)
    marked = flag != 0
    p = rows["p_market"].to_numpy()
    events = rows["event"].to_numpy()[marked]
    ses = []
    for _ in range(draws):
        sim = rows.copy()
        sim["won"] = (rng.random(len(p)) < p).astype(float)
        adj, ev, _, _, _ = signed(sim, flag, "p_market")
        g = pd.Series(adj - adj.mean()).groupby(ev).sum().to_numpy()
        ses.append(math.sqrt((g ** 2).sum()) / len(adj))
    se = float(np.mean(ses))
    z = 2.241403  # two-sided alpha 0.025
    return {"marked": int(marked.sum()), "robbed": int((flag == 1).sum()), "lucky": int((flag == -1).sum()),
            "predicted_se": se, "smallest_detectable": (z + 0.841621) * se}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="count and predict the spread, read no judged result")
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
    archive, flagged = load()
    nxt = next_bouts(archive, flagged)
    rows = harness_rows()
    flag = marked_sides(rows, nxt)
    if a.dry_run:
        print(json.dumps(dry_run(rows, flag), indent=1))
        return
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "flagged_decisions": len(flagged) // 2, "marked": int((flag != 0).sum()),
              "robbed": int((flag == 1).sum()), "lucky": int((flag == -1).sum())}
    if result["marked"] < MIN_MARKED:
        result.update(verdict="STOPPED AT STEP 1", reason=f"{result['marked']} marked sides, fewer than {MIN_MARKED}")
    else:
        result["market"] = arm(rows, flag, "p_market")
        result["blend"] = arm(rows, flag, "p_blend")
        for name, f in (("robbed_only", np.where(flag == 1, 1, 0)), ("lucky_only", np.where(flag == -1, -1, 0))):
            result[name] = arm(rows, f, "p_market")
        m = result["market"]
        result["verdict"] = ("PASS" if m["low"] > 0 else
                             "FAIL (the opposite effect)" if m["high"] < 0 else "FAIL")
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(result["verdict"], json.dumps({k: result.get(k) for k in ("marked", "market", "blend")}, default=float)[:600])


if __name__ == "__main__":
    main()
