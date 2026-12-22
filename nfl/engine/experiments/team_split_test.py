"""Per-team records (N2-01): is the model's record in one team's games a
lasting trait of that team, or chance? One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-22, before this file computed any
record split by team.

  The question. The owner asked to see the model's record per team - on
  totals (over or under the closing total), on winners, and against the
  spread - "maybe we guess over unders really well when one specific team
  plays". The records will be shown either way: they are history. This
  test decides the one sentence shown beside them: whether a team's record
  in one span predicted its record in the next, so the reader knows if a
  good split is worth leaning on.

  What was seen before. The Record tab's backtest (nfl_backtest.line_report)
  reports the totals side at 50.1% of 2,738 bets in 2016-2025 and the
  spread side near 50% - pooled over all teams. No record by team has been
  computed in this repository. Nothing below was tuned.

  The predictions. nfl_model.walk_forward on nfl_model.feature_frame() -
  the very predictions the Record tab's backtest scores: season S from a
  model fitted on seasons before S. Columns used: blend_prob (the pick),
  margin (the model's home margin), total_pred (the model's total).

  The rows. Played games of seasons 2016-2025 (nfl_backtest.CONFIRM),
  regular season and playoffs. Each game counts once for each of its two
  teams, under the franchise's current code (nfl_data.FRANCHISE: OAK ->
  LV, SD -> LAC, STL -> LA). Three kinds of call, as nfl_backtest scores
  them:
    total    the model's side of the closing total: sign(total_pred -
             total_line); right if the final total is on that side. A game
             with no total_line, total_pred equal to the line, or a final
             total on the line (a push) is left out.
    spread   sign(margin - spread_line) against sign(result - spread_line),
             the same exclusions.
    winner   the home side if blend_prob > 0.5, the away side if < 0.5;
             right if that side won. Ties and blend_prob of exactly 0.5
             are left out.

  The halves. A = 2016-2020, B = 2021-2025. Per team and kind, the hit
  rate in A and in B.

  The measure. Per kind, the Pearson correlation r across the 32 teams
  between their A and B hit rates. Its 95% interval: Fisher's z,
  atanh(r) +/- 1.959964 / sqrt(32 - 3).

  The rule. Per kind: "repeated" if the interval's lower end is above 0;
  otherwise "did not repeat". The sentence shown in the app is built from
  this word, r and the interval of each kind (the result file), never
  typed by hand.

  Secondary, reported and never a reason to change the word: a
  permutation p-value for r (team labels of B shuffled 20,000 times, seed
  0, two-sided); the B hit rate of the games of the 5 teams with the best
  A hit rate and of the 5 with the worst (what following a good split
  would have earned); the between-team spread of true hit rates implied
  by each half (observed variance minus the binomial variance, floored at
  0); and the 2026 live log (nfl/data/prediction_history.json, picks with
  a graded result, weeks 6 on): each team's 2026 hit rate per kind beside
  its 2016-2025 rate, with their correlation.

  Smallest detectable effect (G1-03: from --dry-run, which reads no
  outcome against a line and computes no hit rate. With 32 teams the
  interval's half-width in Fisher's z is 1.959964 / sqrt(29) = 0.364; at
  80% power (z 0.841621) the smallest detectable correlation is
  tanh((1.959964 + 0.841621) / sqrt(29)) = 0.478 for every kind. In hit
  rates: with the dry run's count of calls per team per half (games with
  a line and a model side, pushes not yet known), r = 0.478 needs a true
  between-team standard deviation of hit rates of
    total   0.051 (86.3 calls per team per half)
    spread  0.051 (86.3)
    winner  0.051 (86.3)
  i.e. some teams near 55% and some near 45% for real, every season. A
  "did not repeat" smaller than that is not evidence that no team split
  is real; it says the splits cannot be told from chance at this size.
  The kind "per-team split correlation" has fewer than 3 past effects
  (scripts/registered/registry.json): no yardstick to compare with.

  One run; the result file is never overwritten. The plan's text and the
  input files are hashed into team_split_test_plan.sha256 at registration,
  and main() refuses to run if either has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in team_split_test_plan.sha256 and main() refuses to
run if it moves.

  Run once, 2026-12-22 (plan sha256 dcd5b491623d, registered at f7d48fd).
  Result in team_split_test.json. Every kind: DID NOT REPEAT.
    total   r +0.286, interval -0.070 to +0.577 (permutation p 0.11)
    spread  r -0.054, interval -0.395 to +0.301 (p 0.77)
    winner  r +0.219, interval -0.140 to +0.528 (p 0.23)
  Pooled hit rates: totals 49.7% (2016-20) and 50.5% (2021-25); spread
  50.8% and 48.9%; winners 66.4% and 66.5%. The between-team spread of
  true rates the halves imply is 0 to 0.016 - well under the 0.051 the
  test could detect. Following the 5 best totals teams of 2016-2020 hit
  53.2% of their 406 games in 2021-2025 (the 5 worst: 49.4%); this is
  secondary and decides nothing. The 2026 live log's team rates do not
  line up with 2016-2025 either (totals r -0.12, spread +0.09, winners
  +0.15; about 4-5 calls per team).
  What ships: the per-team records, as history with their counts, and
  beside them the sentence built from this file's word - a team's split
  did not predict its next five seasons, so it is shown, not leaned on.

    python nfl/engine/experiments/team_split_test.py [--dry-run | --register]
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nfl_backtest as bt  # noqa: E402
import nfl_data as nd  # noqa: E402

PLAN_FILE = Path(__file__).with_name("team_split_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
HALVES = {"A": (2016, 2020), "B": (2021, 2025)}
KINDS = ("total", "spread", "winner")
Z = 1.959964
POWER_Z = 0.841621
PERMUTATIONS = 20000
TOP = 5
HISTORY = nd.DATA / "prediction_history.json"
INPUTS = {"games": nd.GAMES, "team_games": nd.TEAM_GAMES, "qb_games": nd.QB_GAMES,
          "prediction_history": HISTORY}


# ---------------------------------------------------------------- registration

def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in INPUTS.items()}


def check_plan(path=PLAN_FILE, register=False):
    current, inputs = plan_sha256(), input_hashes()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        moved = [k for k, v in stored["inputs"].items() if inputs.get(k) != v]
        if moved:
            raise SystemExit(f"input files moved since registration: {moved}")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of team_split_test plan_text() and of its input files, written "
                      "before the run; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the calls

def team_code(code):
    return nd.FRANCHISE.get(code, code)


def predictions():
    import nfl_model
    frame = nfl_model.feature_frame()
    preds = nfl_model.walk_forward(frame)
    keep = ["game_id", "season", "week", "game_type", "home", "away", "played",
            "spread_line", "total_line", "result", "total"]
    out = frame[keep].copy()
    for c in ("blend_prob", "margin", "total_pred"):
        out[c] = preds[c].astype(float)
    return out


def calls(frame, outcomes=True):
    """One row per game, team and kind: the call's side, and - only with
    outcomes - whether it was right. Without outcomes no final is read
    against a line (the dry run's counts)."""
    f = frame[frame["played"].astype(bool)].copy()
    rows = []
    for kind, pred, line, out in (("total", "total_pred", "total_line", "total"),
                                  ("spread", "margin", "spread_line", "result")):
        g = f[f[pred].notna() & f[line].notna()]
        side = np.sign(g[pred] - g[line])
        g = g[side != 0].assign(side=side[side != 0])
        if outcomes:
            actual = np.sign(g[out] - g[line])
            g = g[actual != 0].assign(hit=(actual[actual != 0] == g.loc[actual != 0, "side"]).astype(int))
        rows.append(g.assign(kind=kind))
    g = f[f["blend_prob"].notna() & (f["blend_prob"] != 0.5)]
    if outcomes:
        g = g[g["result"] != 0]
        g = g.assign(hit=((g["blend_prob"] > 0.5) == (g["result"] > 0)).astype(int))
    rows.append(g.assign(kind="winner"))
    allk = pd.concat(rows, ignore_index=True)
    both = pd.concat([allk.assign(team=allk["home"].map(team_code)),
                      allk.assign(team=allk["away"].map(team_code))], ignore_index=True)
    both["half"] = np.select([both["season"].between(*HALVES["A"]), both["season"].between(*HALVES["B"])],
                             ["A", "B"], "")
    return both[both["half"] != ""]


def fisher(r, n):
    z, se = math.atanh(max(min(r, 0.999999), -0.999999)), 1 / math.sqrt(n - 3)
    return math.tanh(z - Z * se), math.tanh(z + Z * se)


def implied_sd(rates, counts):
    """The between-team spread of true hit rates a half implies: observed
    variance minus the average binomial variance, floored at 0."""
    noise = float(np.mean(rates * (1 - rates) / counts))
    return math.sqrt(max(0.0, float(np.var(rates, ddof=1)) - noise))


def dry_run(frame):
    c = calls(frame, outcomes=False)
    n = c.groupby(["kind", "half", "team"]).size()
    out = {"teams": int(c["team"].nunique())}
    se = 1 / math.sqrt(out["teams"] - 3)
    r = math.tanh((Z + POWER_Z) * se)
    out["smallest_detectable_r"] = round(r, 3)
    for kind in KINDS:
        per = float(n.loc[kind].mean())
        noise = 0.25 / per
        # r = true / (true + noise)  ->  true = r * noise / (1 - r)
        out[kind] = {"calls_per_team_per_half": round(per, 1),
                     "true_sd_needed": round(math.sqrt(r * noise / (1 - r)), 3)}
    return out


def live_rates(path=HISTORY):
    picks = json.loads(Path(path).read_text()).get("picks", {})
    rows = []
    for p in picks.values():
        for kind, key in (("total", "total_correct"), ("spread", "spread_correct"), ("winner", "correct")):
            if p.get(key) is None:
                continue
            for side in ("home", "away"):
                rows.append({"team": team_code(p[side]), "kind": kind, "hit": int(bool(p[key]))})
    return pd.DataFrame(rows, columns=["team", "kind", "hit"])


def judge(frame):
    c = calls(frame)
    rng = np.random.default_rng(0)
    result = {}
    live = live_rates()
    for kind in KINDS:
        k = c[c["kind"] == kind]
        per = k.groupby(["half", "team"])["hit"].agg(["sum", "count"]).reset_index()
        a = per[per["half"] == "A"].set_index("team")
        b = per[per["half"] == "B"].set_index("team")
        teams = sorted(set(a.index) & set(b.index))
        ra = (a.loc[teams, "sum"] / a.loc[teams, "count"]).to_numpy(float)
        rb = (b.loc[teams, "sum"] / b.loc[teams, "count"]).to_numpy(float)
        r = float(np.corrcoef(ra, rb)[0, 1])
        lo, hi = fisher(r, len(teams))
        perm = np.array([np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(PERMUTATIONS)])
        order = np.argsort(-ra)
        best, worst = [teams[i] for i in order[:TOP]], [teams[i] for i in order[-TOP:]]
        kb = k[k["half"] == "B"]

        def follow(ts):
            g = kb[kb["team"].isin(ts)].drop_duplicates(["game_id"])
            return {"teams": ts, "games": int(len(g)), "hit_rate": float(g["hit"].mean()) if len(g) else None}

        lv = live[live["kind"] == kind].groupby("team")["hit"].agg(["sum", "count"])
        full = k.groupby("team")["hit"].agg(["sum", "count"])
        both = sorted(set(lv.index) & set(full.index))
        live_r = (float(np.corrcoef((lv.loc[both, "sum"] / lv.loc[both, "count"]).to_numpy(float),
                                    (full.loc[both, "sum"] / full.loc[both, "count"]).to_numpy(float))[0, 1])
                  if len(both) > 3 else None)
        result[kind] = {
            "teams": len(teams), "r": r, "lo": lo, "hi": hi,
            "word": "repeated" if lo > 0 else "did not repeat",
            "permutation_p": float(np.mean(np.abs(perm) >= abs(r))),
            "pooled": {h: {"calls": int(len(k[k["half"] == h].drop_duplicates("game_id"))),
                           "hit_rate": float(k[k["half"] == h].drop_duplicates("game_id")["hit"].mean())}
                       for h in HALVES},
            "implied_true_sd": {"A": implied_sd(ra, a.loc[teams, "count"].to_numpy(float)),
                                "B": implied_sd(rb, b.loc[teams, "count"].to_numpy(float))},
            "best_in_A_then_B": follow(best), "worst_in_A_then_B": follow(worst),
            "by_team": {t: {"A": [int(a.loc[t, "sum"]), int(a.loc[t, "count"])],
                            "B": [int(b.loc[t, "sum"]), int(b.loc[t, "count"])]} for t in teams},
            "live_2026": {"teams": len(both), "calls": int(lv["count"].sum()) // 2 if len(lv) else 0,
                          "r_with_2016_2025": live_r},
        }
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the power estimate only; reads no outcome against a line")
    ap.add_argument("--register", action="store_true", help="hash the plan and inputs (once, before the run)")
    a = ap.parse_args(argv)
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return
    t0 = time.time()
    frame = predictions()
    if a.dry_run:
        print(json.dumps(dry_run(frame), indent=1))
        return
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this test runs once")
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "z": Z,
              "halves": HALVES, "kinds": judge(frame)}
    result.update(seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], inputs=stored["inputs"], plan=plan_text())
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print({k: (v["word"], round(v["r"], 3), round(v["lo"], 3), round(v["hi"], 3)) for k, v in result["kinds"].items()})


if __name__ == "__main__":
    main()
