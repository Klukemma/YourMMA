"""The players likeliest to score, second plan - "if he plays". One
pre-registered test of a player's own scoring rate, pooled toward his
position's by an amount the earlier seasons choose, against his position's
share, run once.

PRE-REGISTERED PLAN - written 2026-12-24, before any forecast of this plan
was scored on a judged match.

  Why a second plan. The first (scorers_test.py, run once on 2026-12-24)
  failed: a player's share of his club's goals over its last 38 matches,
  pulled toward his position's share by 5 club goals' worth, lost to his
  position's share alone, and was too spread. Its notes named the fixes a
  new plan could try: a stronger pull, and more of his history. This plan
  makes both a choice of the earlier seasons, reads his whole history on
  file at every top-five club, measures his exposure in his club's EXPECTED
  goals while he was on (not the goals it happened to score), and adds one
  variable: who takes the club's penalties.

  The forecast, for a candidate (soccer_goals.candidates on the club's last
  38 matches, unchanged: he took the field in one of its last 3; his
  minutes the mean of his last 10 appearances over 90; his position group
  G D M F, or U) in a match where his club's expected goals are lam (the
  shown matrix's, as in the first test):
    his history  every appearance of his on file in the five leagues on a
                 day before the match, at any club, with that match's club
                 expected goals lam_j known: minutes m_j, goals g_j (own
                 goals never count), penalty goals q_j; each weighted
                 w_j = 0.5 ** (days before the match / H) (H = None: 1)
    exposure     X = sum w_j * m_j / 90 * lam_j
    pooled rate  without penalties apart:
                   r = (sum w_j g_j + kappa * m_pos) / (X + kappa)
                 with penalties apart:
                   r = (sum w_j (g_j - q_j) + kappa * n_pos) / (X + kappa)
                       + pi * t
                 m_pos (n_pos): his group's goals (non-penalty goals),
                 plus half a goal so that no group's is 0 (no keeper
                 scored in the warm-up), over its exposure X on the
                 warm-up seasons; pi the share of the
                 warm-up's goals that were penalties; t his share of the
                 club's penalty goals over its last 38 matches,
                 t = (his) / (the club's + 1)
    chance       p = 1 - exp(-r * lam * minutes)
    recalibrated p' = 1 / (1 + exp(-(a + b * logit p)))
  The warm-up seasons, ESPN 2019 and 2020 (2019-20, 2020-21), fix m_pos,
  n_pos and pi (warm_priors(); written into the registration).

  The choice, on DEV only. DEV is ESPN 2021 and 2022 (2021-22, 2022-23).
  Every combination of kappa in (5, 10, 20, 40, 80), H in (180, 365, 730,
  None) and penalties apart (no, yes) - 40 - is scored on DEV's rows, each
  with its own (a, b) fitted on DEV's rows (maximum likelihood); the one
  with the lowest DEV log loss after its recalibration is chosen (ties: the
  first in that order), with its (a, b). The yardstick's own recalibration
  (a0, b0) is fitted the same way on DEV.

  The rows. As in the first test: one per candidate who took the field
  (the "if he plays" the number claims), for every final of the top five
  (E0 SP1 I1 D1 F1) whose scoring plays add up and that has line-ups,
  joined to a football-data.co.uk result with a shown matrix, whose club
  has at least 5 earlier matches on file. The outcome: he scored at least
  one goal (own goals apart).

  The judged seasons. CONFIRM is ESPN 2023, 2024 and 2025 (2023-24 to
  2025-26), read once, with the choice and every constant frozen by DEV.
  The first test scored its two forecasts on 2021-2025; this plan's
  forecast was scored on none of them.

  The measure, on CONFIRM. Per row the log loss of each forecast:
    candidate        p' above
    position         1 - exp(-s_pos * lam * minutes), s_pos as in the first
                     test (soccer_goals.POSITION_SHARE) - the forecast that
                     beat the first plan
    position, recal  the same with DEV's (a0, b0) - so a pass cannot come
                     from recalibration alone: the player's own rate must
                     add to it
  d = candidate's less each yardstick's. Mean d, its standard error
  clustered by ISO week, and a 95% interval from a cluster bootstrap over
  the weeks (2,000 resamples, seed 20261223; goals_data.bootstrap).

  The rule. PASS when CONFIRM has at least 10,000 rows AND the bootstrap
  interval's upper end is below 0 for BOTH differences. Anything else
  fails: nothing ships but the record, in the README. Reported beside it,
  deciding nothing: the DEV table of all 40; Brier scores; n and both mean
  d per league and per season; the candidate's calibration in bins of its
  chance (0-0.05, 0.05-0.1, 0.1-0.15, 0.15-0.2, 0.2-0.3, 0.3-0.4, 0.4-0.5,
  0.5-1) and in the large; for the three candidates of each club with the
  highest candidate chance - the card's list - how many took the field and,
  of those, how many scored against the chances given; the first plan's
  share forecast on the same rows.

  One look. main() refuses to run if the result file exists, and checks
  the plan's hash, the input files' hashes and the warm-up priors against
  the registration. --dry-run reads no goal of a DEV or CONFIRM match.

  If it passes, the opened card of a top-five match lists each club's
  three likeliest scorers by this forecast, with their chance "if he plays"
  and this test's numbers beside it; no other league lists any. Whether a
  player will play - injury, suspension, rotation - is not measured and is
  never claimed; the card says so.

  Smallest detectable effect: about 0.0011 nats a row against the
  position share (two-sided 95%, 80% power: scripts/power_check.mde of the
  standard error predicted from the forecasts alone, clustered by ISO week,
  on --dry-run's stand-in - ESPN 2020's 49,533 rows from 1,822 finals, the
  priors from 2019 alone, kappa 20, H 365, no penalties apart, no
  recalibration: 0.00064, a smallest detectable effect of 0.0018 - scaled
  to the about 143,000 rows CONFIRM's 5,253 finals that add up give at
  2020's 27.2 a match: 0.00038). Against the position share recalibrated
  it was not predicted apart (its recalibration is fitted on DEV); it is of
  the same order. The first test measured its own forecast 0.0015 worse
  than the position share (95% +0.0007 to +0.0022); no forecast of this
  kind has been measured better here, so a real gain smaller than 0.0011
  may well not show.

POST-REGISTRATION NOTES - below this line; the hashed plan ends above.

  2026-12-24, before the one run. The first launch stopped at the priors
  check, before any DEV or CONFIRM row was built: the priors recomputed
  from the run's wider load (ESPN 2019-2025, the same warm-up appearances)
  matched the registered ones only to about 1e-15 - the same sums added in
  another order - and the check compared them exactly. The check now
  allows a relative difference of 1e-12, and the run uses the registered
  priors themselves. The plan, its hash and every input are unchanged.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE.parents[1] / "scripts"))

import espn_goals as eg                  # noqa: E402
import soccer_data as sd                 # noqa: E402
import soccer_goals as sg                # noqa: E402
from experiments import goals_data as gd  # noqa: E402

PLAN_START = "PRE-REGISTERED PLAN"
PLAN_END = "POST-REGISTRATION NOTES"
PLAN_FILE = Path(__file__).with_name("scorers_v2_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")

LEAGUES = ("E0", "SP1", "I1", "D1", "F1")
WARM = (2019, 2020)
DEV = (2021, 2022)
CONFIRM = (2023, 2024, 2025)
KAPPAS = (5, 10, 20, 40, 80)
HALF_LIVES = (180, 365, 730, None)
PENALTY = (False, True)
MIN_ROWS = 10000
BINS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 1.0)
EPOCH = pd.Timestamp("2000-01-01")


def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_files():
    files = []
    for code in LEAGUES:
        slug = eg.slug_of(code)
        for y in WARM + DEV + CONFIRM:
            for p in (eg.season_path(slug, y), eg.season_path(slug, y, players=True)):
                if p.exists():
                    files.append(p)
    return files


def file_hashes():
    root = ENGINE.parents[1]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files()}


def _day_num(day):
    return (pd.Timestamp(day) - EPOCH).days


# ---------------------------------------------------------------- the inputs

def lam_by_club(seasons, frame=None, walked=None, log=print, root=None):
    """{(event id, ESPN team id): the club's expected goals in the shown
    matrix} for every ESPN final of `seasons` that joins a football-data.co.uk
    match with a shown matrix; and the join report. root: the ESPN store
    (espn_goals.OUT, read at call time, when None)."""
    frame = sd.load_matches(leagues="all") if frame is None else frame
    if walked is None:
        idx, _, info, _, _ = gd.matrices(frame, log)
    else:
        idx, _, info = walked[:3]
    pos = {i: k for k, i in enumerate(idx)}
    lam, nu = info["lam"].to_numpy(float), info["nu"].to_numpy(float)
    src = info["source"].to_numpy()
    espn, _ = gd.espn_frame(LEAGUES, seasons, eg.OUT if root is None else root)
    if not len(espn):
        return {}, {}, espn
    joined, report = gd.join(espn, frame, LEAGUES)
    out = {}
    for r in joined.itertuples():
        k = pos.get(r.fd)
        if k is None or not isinstance(src[k], str):
            continue
        out[(str(r.event_id), str(r.home_id))] = float(lam[k])
        out[(str(r.event_id), str(r.away_id))] = float(nu[k])
    return out, report, joined


def penalties(matches):
    """({(event, athlete): penalty goals}, {(event, team): penalty goals}),
    own goals apart, from the scoring plays of matches that add up."""
    by_a, by_t = defaultdict(int), defaultdict(int)
    for m in matches:
        if str(m.get("goals_ok")) not in ("True", "true", "1"):
            continue
        for g in eg.decode_goals(m.get("goals")):
            if g.get("pen") and not g.get("own"):
                by_a[(str(m["event_id"]), str(g.get("athlete")))] += 1
                by_t[(str(m["event_id"]), str(g.get("team")))] += 1
    return dict(by_a), dict(by_t)


def timelines(clubs, lam_of, pen_a):
    """{athlete: dict of numpy arrays in kickoff order: t (day number), x
    (minutes / 90 * lam), g (goals), q (penalty goals), grp (position group),
    season} over every appearance whose club's lam is known."""
    raw = defaultdict(list)
    for (league, club), lst in clubs.items():
        for r in lst:
            lam = lam_of.get((r["event_id"], club))
            if lam is None or not np.isfinite(lam):
                continue
            t = _day_num(r["day"])
            for aid, (on, off, goals, p) in r["apps"].items():
                m = max(0, off - on)
                raw[aid].append((r["kickoff"], t, m / sg.FULL * lam, goals, pen_a.get((r["event_id"], aid), 0),
                                 sg.position_group(p)))
    out = {}
    for aid, rows in raw.items():
        rows.sort()
        out[aid] = {"t": np.array([x[1] for x in rows], float), "x": np.array([x[2] for x in rows], float),
                    "g": np.array([x[3] for x in rows], float), "q": np.array([x[4] for x in rows], float),
                    "grp": [x[5] for x in rows]}
    return out


def priors(tl, lo_day, hi_day):
    """m_pos (goals over exposure), n_pos (non-penalty goals over exposure)
    per group and U, and pi (penalty goals over goals), from appearances on
    days lo_day <= day < hi_day (day numbers)."""
    g, n, x = defaultdict(float), defaultdict(float), defaultdict(float)
    for a in tl.values():
        sel = (a["t"] >= lo_day) & (a["t"] < hi_day)
        for i in np.flatnonzero(sel):
            k = a["grp"][i]
            g[k] += a["g"][i]
            n[k] += a["g"][i] - a["q"][i]
            x[k] += a["x"][i]
    m_pos = {k: (g[k] + 0.5) / x[k] for k in sorted(x) if x[k] > 0}
    n_pos = {k: (n[k] + 0.5) / x[k] for k in sorted(x) if x[k] > 0}
    tot_x = sum(x.values())
    m_pos["U"] = (sum(g.values()) + 0.5) / tot_x
    n_pos["U"] = (sum(n.values()) + 0.5) / tot_x
    tot_g = sum(g.values())
    return {"m_pos": m_pos, "n_pos": n_pos, "pi": (tot_g - sum(n.values())) / tot_g if tot_g else 0.0}


def warm_priors(tl=None):
    if tl is None:
        tl = _inputs(WARM)["tl"]
    return priors(tl, _day_num("2019-07-01"), _day_num("2021-07-01"))


def _inputs(seasons, log=print):
    ms, ps = eg.load(LEAGUES, seasons)
    clubs = sg.club_matches(ms, ps, eg.decode_goals)
    lam_of, report, joined = lam_by_club(seasons, log=log)
    pen_a, pen_t = penalties(ms)
    return {"clubs": clubs, "lam_of": lam_of, "report": report, "joined": joined, "pen_a": pen_a, "pen_t": pen_t,
            "tl": timelines(clubs, lam_of, pen_a)}


# ---------------------------------------------------------------- the rows

def _decayed(a, day, half_lives):
    """{H: (sum w g, sum w (g - q), sum w x)} over a's appearances before day."""
    k = bisect_left(a["t"].tolist(), day) if len(a["t"]) else 0
    out = {}
    for H in half_lives:
        if k == 0:
            out[H] = (0.0, 0.0, 0.0)
            continue
        t = a["t"][:k]
        w = np.ones(k) if H is None else 0.5 ** ((day - t) / H)
        g, q, x = a["g"][:k], a["q"][:k], a["x"][:k]
        out[H] = (float((w * g).sum()), float((w * (g - q)).sum()), float((w * x).sum()))
    return out


def build(seasons, inp, half_lives=HALF_LIVES, shares=None):
    """Every candidate row of the joined finals of `seasons`."""
    clubs, lam_of, tl, pen_a, pen_t = inp["clubs"], inp["lam_of"], inp["tl"], inp["pen_a"], inp["pen_t"]
    joined = inp["joined"]
    out = []
    for r in joined[joined["season"].isin(seasons)].itertuples():
        for side in ("home_id", "away_id"):
            club = str(getattr(r, side))
            rate = lam_of.get((str(r.event_id), club))
            if rate is None or not np.isfinite(rate):
                continue
            lst = clubs.get((r.league, club)) or []
            me = next((x for x in lst if x["event_id"] == str(r.event_id)), None)
            if me is None:
                continue
            hist = sg.history_before(lst, r.day)
            if len(hist) < sg.MIN_HISTORY:
                continue
            cands = sg.candidates(hist)
            club_pen = sum(pen_t.get((h["event_id"], club), 0) for h in hist)
            day = _day_num(r.day)
            for aid, c in cands.items():
                played = aid in me["apps"]
                mine = sum(pen_a.get((h["event_id"], aid), 0) for h in hist if aid in h["apps"])
                sums = _decayed(tl[aid], day, half_lives) if aid in tl else {H: (0.0, 0.0, 0.0) for H in half_lives}
                ch = sg.chances(c, rate, shares)
                row = {"league": r.league, "season": int(r.season), "day": r.day, "event": str(r.event_id),
                       "club": club, "athlete": aid, "pos": c["pos"], "played": played, "lam": rate,
                       "minutes": c["minutes"], "t_pen": mine / (club_pen + 1),
                       "y": (me["apps"][aid][2] > 0) if played else None,
                       "position": ch["position"], "share_v1": ch["share"]}
                for H, (g, gn, x) in sums.items():
                    row[f"g_{H}"], row[f"gn_{H}"], row[f"x_{H}"] = g, gn, x
                out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- the forecast

def chance(rows, kappa, H, pen, pri):
    """The un-recalibrated chance of every row for one combination."""
    grp = rows["pos"].map(lambda k: k if k in pri["m_pos"] else "U")
    x = rows[f"x_{H}"].to_numpy(float)
    if pen:
        prior = grp.map(pri["n_pos"]).to_numpy(float)
        r = (rows[f"gn_{H}"].to_numpy(float) + kappa * prior) / (x + kappa) + pri["pi"] * rows["t_pen"].to_numpy(float)
    else:
        prior = grp.map(pri["m_pos"]).to_numpy(float)
        r = (rows[f"g_{H}"].to_numpy(float) + kappa * prior) / (x + kappa)
    return 1 - np.exp(-r * rows["lam"].to_numpy(float) * rows["minutes"].to_numpy(float))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def fit_recal(p, y, iters=50):
    """(a, b) of p' = sigmoid(a + b logit p), maximum likelihood (Newton)."""
    z = _logit(p)
    y = np.asarray(y, float)
    a, b = 0.0, 1.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a + b * z)))
        w = q * (1 - q)
        g = np.array([(q - y).sum(), ((q - y) * z).sum()])
        h = np.array([[w.sum(), (w * z).sum()], [(w * z).sum(), (w * z * z).sum()]])
        step = np.linalg.solve(h, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a), float(b)


def recal(p, ab):
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * _logit(p))))


def _loss(p, y):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def choose(dev, pri):
    """The DEV table and the chosen combination (with its recalibration)."""
    played = dev[dev["played"]]
    y = played["y"].astype(float).to_numpy()
    table, best = [], None
    for kappa in KAPPAS:
        for H in HALF_LIVES:
            for pen in PENALTY:
                p = chance(played, kappa, H, pen, pri)
                ab = fit_recal(p, y)
                ll = float(_loss(recal(p, ab), y).mean())
                row = {"kappa": kappa, "half_life": H, "penalties_apart": pen, "a": ab[0], "b": ab[1],
                       "log_loss_raw": float(_loss(p, y).mean()), "log_loss": ll}
                table.append(row)
                if best is None or ll < best["log_loss"]:
                    best = row
    ab0 = fit_recal(played["position"].to_numpy(float), y)
    return table, best, ab0


# ---------------------------------------------------------------- the judgement

def judge(rows, best, ab0, pri):
    rows = rows.copy()
    rows["candidate"] = recal(chance(rows, best["kappa"], best["half_life"], best["penalties_apart"], pri),
                              (best["a"], best["b"]))
    rows["position_recal"] = recal(rows["position"].to_numpy(float), ab0)
    played = rows[rows["played"]]
    y = played["y"].astype(float).to_numpy()
    w = gd.week(played["day"])
    arms = ("candidate", "position", "position_recal", "share_v1")
    ll = {a: _loss(played[a], y) for a in arms}
    diffs = {f"candidate_minus_{a}": gd.bootstrap(ll["candidate"] - ll[a], w) for a in ("position", "position_recal")}
    passed = bool(len(played) >= MIN_ROWS and all(d["hi"] is not None and d["hi"] < 0 for d in diffs.values()))
    p = played["candidate"].to_numpy(float)
    b = np.clip(np.digitize(p, BINS[1:-1]), 0, len(BINS) - 2)
    cal = [{"lo": BINS[i], "hi": BINS[i + 1], "rows": int((b == i).sum()),
            "mean_p": float(p[b == i].mean()) if (b == i).any() else None,
            "observed": float(y[b == i].mean()) if (b == i).any() else None} for i in range(len(BINS) - 1)]
    rows["rank"] = rows.groupby(["event", "club"])["candidate"].rank(ascending=False, method="first")
    top = rows[rows["rank"] <= sg.TOP]
    tp = top[top["played"]]
    listed = {"listed": int(len(top)), "took_the_field": int(len(tp)),
              "share_played": float(len(tp) / len(top)) if len(top) else None,
              "scored": int(tp["y"].astype(bool).sum()), "mean_p": float(tp["candidate"].mean()) if len(tp) else None,
              "observed": float(tp["y"].astype(float).mean()) if len(tp) else None}
    per = {}
    for key, col, vals in (("by_league", "league", LEAGUES), ("by_season", "season", CONFIRM)):
        per[key] = {str(v): {"n": int(s.sum()),
                             "candidate_minus_position": float((ll["candidate"] - ll["position"])[s].mean()),
                             "candidate_minus_position_recal": float((ll["candidate"] - ll["position_recal"])[s].mean())}
                    for v in vals for s in [(played[col] == v).to_numpy()] if s.any()}
    registry = [{"arm": k.replace("_", " "), "kind": "soccer anytime scorer log loss", "n": v["n"], "effect": v["mean"],
                 "lo": v["lo"], "hi": v["hi"], "alpha": 0.05, "se": v["se"], "better": "lower"}
                for k, v in diffs.items()]
    return {"verdict": "PASS" if passed else ("FAIL (too few rows)" if len(played) < MIN_ROWS else "FAIL"),
            "rule": f"CONFIRM n >= {MIN_ROWS} and the bootstrap 95% upper end of both mean d < 0",
            "rows": int(len(played)), "candidates_not_played": int((~rows["played"]).sum()),
            "scored_rate": float(y.mean()), "log_loss": {a: float(v.mean()) for a, v in ll.items()},
            "brier": {a: float(((played[a].to_numpy(float) - y) ** 2).mean()) for a in arms},
            "differences": diffs, "calibration": {"bins": cal, "in_the_large": {"mean_p": float(p.mean()),
                                                                                 "observed": float(y.mean())}},
            "listed_top3": listed, **per, "registry": registry}


# ---------------------------------------------------------------- registration

def _same_priors(a, b, tol=1e-12):
    """Equal up to floating-point summation order (the note of 2026-12-24)."""
    def flat(d):
        return {f"{k}.{j}": v for k, x in d.items() for j, v in (x.items() if isinstance(x, dict) else [("", x)])}
    fa, fb = flat(a), flat(b)
    return fa.keys() == fb.keys() and all(abs(fa[k] - fb[k]) <= tol * max(1.0, abs(fb[k])) for k in fa)


def check_plan(path=PLAN_FILE, register=False, pri=None):
    current = plan_sha256()
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["sha256"] != current:
            raise SystemExit(f"the pre-registered plan has changed since {stored['registered_at']}: "
                             f"{stored['sha256'][:12]} -> {current[:12]}")
        if stored["inputs"] != file_hashes():
            raise SystemExit("the input files differ from the registered ones")
        if pri is not None and not _same_priors(pri, stored["warm_priors"]):
            raise SystemExit("the warm-up priors are not the registered ones")
        return stored
    if not register:
        raise SystemExit("not registered: run with --register first, commit and push the .sha256")
    stored = {"sha256": current, "inputs": file_hashes(), "warm_priors": warm_priors(),
              "position_share": sg.POSITION_SHARE,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of scorers_v2_test plan_text(), every input file and the warm-up priors, written "
                      "before any forecast of this plan was scored on a DEV or CONFIRM match; main() refuses to "
                      "run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


def dry_run(log=print):
    """The predicted standard error against the position share from
    forecasts alone, on a stand-in: ESPN 2020's rows, priors from 2019,
    kappa 20, H 365, no penalties apart, no recalibration. Reads no goal of
    a DEV or CONFIRM match."""
    import power_check
    inp = _inputs(WARM, log)
    pri = priors(inp["tl"], _day_num("2019-07-01"), _day_num("2020-07-01"))
    rows = build((2020,), inp, half_lives=(365,))
    played = rows[rows["played"]]
    p1 = chance(played, 20, 365, False, pri)
    p0 = played["position"].to_numpy(float)
    w = gd.week(played["day"])
    se = power_check.predicted_se(list(p0), list(p1), list((p0 + p1) / 2), list(w))
    finals = int(played["event"].nunique())
    index = json.loads((eg.OUT / "index.json").read_text())
    confirm_finals = int(sum((index.get(eg.slug_of(code), {}).get(str(y)) or {}).get("goals_ok", 0)
                             for code in LEAGUES for y in CONFIRM))
    out = {"stand_in": "ESPN 2020 rows, priors from 2019, kappa 20, H 365, no penalties apart, no recalibration",
           "rows": int(len(played)), "finals": finals, "rows_per_final": len(played) / finals,
           "predicted_se": se, "smallest_detectable_effect": power_check.mde(se, 0.05)}
    for planned in (120000, 147000, 170000):
        s = se * (len(played) / planned) ** 0.5
        out[f"at_{planned}"] = {"se": s, "smallest_detectable_effect": power_check.mde(s, 0.05)}
    out["confirm_finals_adding_up"] = confirm_finals
    out["confirm_rows_expected"] = confirm_finals * len(played) / finals
    return out


def run(log=print):
    t0 = time.time()
    inp = _inputs(WARM + DEV + CONFIRM, log)
    stored = check_plan(pri=warm_priors(inp["tl"]))
    pri = stored["warm_priors"]
    log("   DEV rows")
    dev = build(DEV, inp)
    table, best, ab0 = choose(dev, pri)
    log(f"   chosen {best}")
    log("   CONFIRM rows")
    conf = build(CONFIRM, inp)
    result = dict(judge(conf, best, ab0, pri), chosen=best, position_recal=list(ab0), dev_table=table,
                  dev_rows=int(dev["played"].sum()), warm_priors=pri, join=inp["report"],
                  position_share=sg.POSITION_SHARE,
                  generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  seconds=round(time.time() - t0, 1), plan_sha256=stored["sha256"],
                  plan_registered_at=stored["registered_at"], plan=plan_text())
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="the predicted SE on a stand-in; no judged outcome")
    ap.add_argument("--register", action="store_true", help="hash the plan, the inputs and the priors (once)")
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
    print(result["verdict"], json.dumps(result["differences"], default=float))


if __name__ == "__main__":
    main()
