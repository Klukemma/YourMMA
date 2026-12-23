"""Can the cross-league Elo pick the European cups, the Copa Libertadores,
and the leagues ESPN carries that football-data.co.uk does not? One
pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-23, before this file computed the log
loss of any competition below.

  The question. football-data.co.uk prices and rates none of these
  competitions, so the app has nothing to pick them with but its own
  rating. Rule (b) of soccer_leagues says a league gets the model's own pick
  only where the model beat the league's base rates in log loss in BOTH of
  its periods; else "no pick until priced". This test applies that rule -
  and one more baseline - to each competition here.

  The model. soccer_elo (its docstring): one walk-forward Elo over every
  football-data.co.uk result on file (all 38 leagues, 2005-06 on) and ESPN's
  results of these competitions (soccer/data/espn_history/), each match
  rated from the ratings at the start of its day (ESPN's few matches listed
  twice - the same clubs on the same day - kept once: soccer_comps.
  load_history). A cup club is
  football-data.co.uk's club where soccer_comps.club_map maps its ESPN id
  (soccer_feed's reviewed tables by id, then soccer_comps.CUP_CLUBS, checked
  by hand; the map is hashed at registration), else ESPN's own. Fixed: H 65,
  K_CLUB 20, TIER_STEP 150, NEW_Q 0.2. The chances: soccer_elo's ordered
  logit on x = (T_home - T_away) / 100 and h = 1 off a neutral ground (a
  one-match cup final is neutral), fitted once per judged season on rows of
  earlier seasons only (below).

  THE CUPS (UCL, UEL, UECL; LIB, the Copa Libertadores).
    Rows judged: every main-stage match (soccer_comps.is_main: not the
      qualifying rounds) with a result at 90 minutes (normal time, or after
      extra time where ESPN's scoring plays read the score at 90; the rest
      are counted and left out). Qualifying rounds, and matches without a
      90-minute score, still move the ratings.
    Periods (ESPN's season year, the year a season starts):
      UCL   DEV 2009-2016, CONFIRM 2017-2025 (2004-2008 warm up)
      UEL   DEV 2010-2016, CONFIRM 2017-2025 (2009, its first season on
            file, has no earlier season for a base rate)
      UECL  DEV 2021-2022, CONFIRM 2023-2025 (its five complete seasons)
      LIB   DEV 2009-2016, CONFIRM 2017-2025 (2007-2008 warm up; ESPN's
            season year is the edition's year less one to 2014 - its 2014 is
            the 2015 edition - and the edition's year from 2016; its main
            stage is the group stage and the knock-out rounds after it)
      2026 is live and never judged. A season ESPN does not have is
      skipped and said so.
    The mapping: fitted on the main-stage rows of the judged cup's
      continent's cups (UCL, UEL and UECL together; LIB alone) from seasons
      before the judged one.
    Candidates - the only choice made, on DEV: K_LEAGUE in {0, 5, 10, 20}
      (0: a plain club Elo with no league level) x UNKNOWN_L in {-100,
      -200} (a country with no league on file starts that far below an
      average top division): eight walks. The one with the lowest DEV log
      loss, pooled over the four cups' DEV rows (each once), is THE MODEL;
      nothing else is chosen, and CONFIRM is judged on it alone.
    Baselines, on the same rows:
      B  the cup's own home / draw / away frequencies over its earlier
         seasons' main-stage rows (UECL's first season: the European cups'
         pooled) - rule (b)'s base rate;
      H  the plain home edge: the same ordered logit with b = 0, fitted on
         the same rows as the model's mapping - the home edge and the
         neutral finals, nothing of the clubs.

  THE LEAGUES (KSA - the Saudi Pro League - first, then AUS, KOR, CRO,
  CZE, ISR, COL, CHI, URU, EGY: whichever ESPN has).
    The model: THE MODEL's walk (the candidate the cups' DEV chose: a
      Croatian, Czech or Israeli club's cup matches move its rating too, and
      a club is ESPN's one club in its league and in the cups); the mapping
      fitted per league on its own earlier seasons.
    Rows judged: every match of the league's season as ESPN lists it
      (regular season and play-offs alike) with a score at 90 minutes (a
      play-off decided in extra time with no reading of its 90 minutes is
      left out, as in the cups).
    Periods, by rule from what is on file at registration (no result is
      read to set them): the league's seasons with at least 100 final
      matches, through 2025; the first is a warm-up; of the rest, in order,
      DEV is the first half (rounded down) and CONFIRM the rest. Fewer than
      three after the warm-up: "not enough history to measure" - listed in
      the app, no pick, with that reason. (Set from the seasons' counts on
      file, before any was scored: ESPN's clubs' schedules give the Saudi
      Pro League from 2022-23 only, four seasons of 241-306 matches - one
      DEV season, two CONFIRM: a weak test, as its smallest detectable
      effect says.)
    Baselines: B the league's own frequencies over its earlier seasons
      (from the warm-up on); H the home edge alone, fitted on the same rows.

  THE RULE, per competition: the model's mean log loss below B's AND below
  H's, in DEV AND in CONFIRM (point estimates, as rule (b)). PASS: matches
  with no price get the model's own pick, labelled the model alone, with
  its own record and caveats. FAIL: "no pick until priced" and the reason
  with these numbers; nothing else ships. Rule (c): the Elo prices no
  goals, so no over/under, both-teams-to-score or score number is measured
  or shown for any of them.

  Reported, never part of the rule: each comparison's paired difference
  with a 95% interval clustered by match day (z = 1.96); accuracy (the
  likeliest outcome); the counts left out; every candidate's DEV log loss;
  each period's calibration of the home chance in fifths.

  Smallest detectable effect (G1-03: from --dry-run, which scores no row -
  it walks and fits exactly as the run does, then computes no log loss: the
  predicted standard error of the mean paired log-loss difference model
  minus B, with the model's own chances as the outcome chances
  (scripts/power_check's method for three outcomes), clustered by match
  day; candidate K_LEAGUE 10, UNKNOWN_L -100; MDE = (1.96 + 0.84) x SE,
  80% power at the two-sided z = 1.96):
  (mean log loss per match; the leagues' days are counted too)
    UCL  dev     2009-2016  1,000 matches on 232 days  MDE 0.0413
    UCL  confirm 2017-2025  1,247 matches on 268 days  MDE 0.0360
    UEL  dev     2010-2016  1,437 matches on 123 days  MDE 0.0269
    UEL  confirm 2017-2025  1,611 matches on 165 days  MDE 0.0284
    UECL dev     2021-2022    282 matches on  34 days  MDE 0.0665
    UECL confirm 2023-2025    447 matches on  52 days  MDE 0.0584
    LIB  dev     2009-2016    879 matches on 371 days  MDE 0.0348
    LIB  confirm 2017-2025  1,126 matches on 403 days  MDE 0.0312
    KSA  dev     2023-2023    306 matches              MDE 0.0762
    KSA  confirm 2024-2025    612 matches              MDE 0.0563
    AUS  dev     2010-2017  1,145 matches              MDE 0.0157
    AUS  confirm 2018-2025  1,273 matches              MDE 0.0182
    KOR  ESPN has no season of it with 100 final matches
    CRO  ESPN has no season of it with 100 final matches
    CZE  ESPN has no season of it with 100 final matches
    ISR  dev     2017-2020    904 matches              MDE 0.0390
    ISR  confirm 2021-2024    959 matches              MDE 0.0364
    COL  dev     2011-2017  2,666 matches              MDE 0.0095
    COL  confirm 2018-2025  3,284 matches              MDE 0.0113
    CHI  dev     2011-2017  1,758 matches              MDE 0.0137
    CHI  confirm 2018-2025  1,973 matches              MDE 0.0115
    URU  dev     2011-2017  1,613 matches              MDE 0.0188
    URU  confirm 2018-2025  2,318 matches              MDE 0.0167
    EGY  ESPN has no season of it with 100 final matches
  The kind "soccer model alone against base rates" has no past effect in
  scripts/registered/registry.json: no yardstick. A model that beats its
  base rate by less than these can fail the rule by chance; a fail is not
  evidence that the rating carries nothing.

  The inputs: every result with a kickoff before 2026-07-01 (after the last
  judged season's last match) on file at registration - football-data.co.uk's
  archive and ESPN's history; the predict runs keep adding later results,
  which the test never reads. One run; the result file is never overwritten.
  The plan's text, the club map and those rows (not the files, which grow)
  are hashed into comps_test_plan.sha256 at registration, and main() refuses
  to run if any has moved.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in comps_test_plan.sha256 and main() refuses to run
if it moves.

  Registered 2026-12-23T19:06:29Z (pushed before the run), run once the same
  evening: comps_test.json. Read it for the numbers; in words:

  - THE MODEL: K_LEAGUE 10, UNKNOWN_L -100 (the dry run's candidate, chosen
    again on DEV; K_LEAGUE 0 - no league level - was the worst pair).
  - EVERY competition with history PASSED: below its own rates and below the
    home edge alone in both periods, and every paired interval clear of
    zero - UCL, UEL, UECL, LIB; KSA, AUS, ISR, COL, CHI, URU. The cups'
    margins are the widest (a cup puts clubs of very different strength
    together, which a cup's own rates cannot see); the leagues' narrowest in
    AUS, COL and CHI, still above their smallest detectable effects.
  - KOR, CRO, CZE, EGY: no history (ESPN answered HTTP 400 on their day walk;
    Czechia's teams page lists no club) - not measured, not in the app.
  - In a league the home edge alone is a constant (no neutral grounds), so
    there it is the league's own rates refitted: the two baselines agree.
  - What passing means: better than knowing nothing about the clubs. It is
    NOT a comparison with the betting market, which no history here has;
    in the football-data.co.uk leagues the model alone scored worse than
    the market in every group measured, so these picks carry the caveat
    that no price was measured.
  - Matches left out (main stage, no 90-minute reading): 2 in UCL, 2 in LIB.
    ESPN lists a few placeholder sides ("A/B", the winner of a tie still to
    play) - kept as ESPN's own clubs; they are a handful of rows.

    python soccer/engine/experiments/comps_test.py [--dry-run | --register]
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
import soccer_comps as sc  # noqa: E402
import soccer_data as sd  # noqa: E402
import soccer_elo as se  # noqa: E402

PLAN_FILE = Path(__file__).with_name("comps_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
CUP_PERIODS = {"UCL": {"dev": (2009, 2016), "confirm": (2017, 2025), "warm": (2004, 2008)},
               "UEL": {"dev": (2010, 2016), "confirm": (2017, 2025), "warm": (2009, 2009)},
               "UECL": {"dev": (2021, 2022), "confirm": (2023, 2025), "warm": None},
               "LIB": {"dev": (2009, 2016), "confirm": (2017, 2025), "warm": (2007, 2008)}}
CANDIDATES = [(k, u) for k in (0.0, 5.0, 10.0, 20.0) for u in (-100.0, -200.0)]
DRY_CANDIDATE = (10.0, -100.0)
LAST_SEASON = 2025
CUTOFF = "2026-07-01"
MIN_FINALS = 100
Z = 1.959964
POWER_Z = 0.841621


# ---------------------------------------------------------------- registration

def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def _hash_rows(frame):
    cols = sorted(frame.columns)
    text = frame[cols].sort_values(cols[:1] + [c for c in ("day", "home", "away", "event_id") if c in cols],
                                   kind="stable").to_csv(index=False)
    return hashlib.sha256(text.encode()).hexdigest()


def input_hashes():
    ids = json.dumps(sorted(sc.club_map().items()), separators=(",", ":"))
    games, _ = load()
    dom = games[games["comp"].isna()][["day", "league", "home", "away", "hg", "ag"]]
    esp = games[games["comp"].notna()][["day", "comp", "event_id", "home", "away", "hg", "ag", "y", "neutral",
                                         "home_country", "away_country", "season", "main"]]
    return {"matches": _hash_rows(dom.astype(str)), "espn_history": _hash_rows(esp.astype(str)),
            "club_map": hashlib.sha256(ids.encode()).hexdigest()}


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
              "note": "sha256 of comps_test plan_text(), the match archive, ESPN's history and the club map, "
                      "written before the run; main() refuses to run if any moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the rows

def load():
    """(games, rows): every result before CUTOFF as soccer_elo games, and
    ESPN's events before it."""
    matches = sd.load_matches(leagues="all")
    matches = matches[matches["date"].astype(str) < CUTOFF]
    rows = [r for r in sc.load_history() if str(r["kickoff_utc"]) < CUTOFF]
    games = sc.all_games(matches, rows, sc.club_map())
    return games[games["day"] < CUTOFF].reset_index(drop=True), rows


def league_periods(games):
    """Each league's periods by the plan's rule (counts only, no result):
    {code: {"warm", "dev", "confirm"} or {"short": reason, "seasons"}}."""
    out = {}
    for c in sc.LEAGUES:
        g = games[(games["comp"] == c) & games["final"].astype(bool)]
        counts = g.groupby("season").size() if len(g) else pd.Series(dtype=int)
        ok = sorted(int(s) for s, n in counts.items() if n >= MIN_FINALS and s <= LAST_SEASON)
        if not ok:
            out[c] = {"short": "ESPN has no season of it with 100 final matches", "seasons": {}}
            continue
        warm, rest = ok[0], ok[1:]
        if len(rest) < 3:
            out[c] = {"short": f"not enough history to measure: {len(rest)} season(s) after the warm-up "
                               f"({warm}), three needed", "seasons": {int(k): int(v) for k, v in counts.items()}}
            continue
        k = len(rest) // 2
        out[c] = {"warm": warm, "dev": (rest[0], rest[k - 1]), "confirm": (rest[k], rest[-1]),
                  "dev_seasons": rest[:k], "confirm_seasons": rest[k:],
                  "seasons": {int(k2): int(v) for k2, v in counts.items()}}
    return out


def _freq(y):
    y = np.asarray(y, int)
    return np.bincount(y, minlength=3) / max(len(y), 1)


def predictions(games, res, comps, fit_pool, base_pool, seasons):
    """Per judged row of `comps` in `seasons`: the model's, B's and H's
    chances. fit_pool(comp) -> the comps whose earlier rows fit the
    mapping; base_pool(comp, season) -> the comps whose earlier rows give
    B. Returns a DataFrame (one row per judged match)."""
    g = games.join(res)
    g = g[g["comp"].notna()].copy()
    g["x"] = (g["t_home"] - g["t_away"]) / 100.0
    g["h"] = (~g["neutral"].astype(bool)).astype(float)
    g["season"] = g["season"].astype(int)
    g["main"] = g["main"].astype(bool)
    out = []
    cache = {}
    for c in comps:
        for s in seasons[c]:
            judged = g[(g["comp"] == c) & (g["season"] == s) & g["main"] & g["y"].notna()]
            if not len(judged):
                continue
            pool = tuple(fit_pool(c))
            key = (pool, s)
            if key not in cache:
                tr = g[g["comp"].isin(pool) & (g["season"] < s) & g["main"] & g["y"].notna()]
                cache[key] = (se.fit_ordered(tr["x"], tr["h"], tr["y"].astype(int)),
                              se.fit_ordered(tr["x"], tr["h"], tr["y"].astype(int), with_gap=False), len(tr))
            pm, ph, ntr = cache[key]
            bp = tuple(base_pool(c, s))
            btr = g[g["comp"].isin(bp) & (g["season"] < s) & g["main"] & g["y"].notna()]
            base = _freq(btr["y"].astype(int))
            p = se.ordered_probs(pm, judged["x"], judged["h"])
            q = se.ordered_probs(ph, judged["x"], judged["h"])
            out.append(pd.DataFrame({
                "comp": c, "season": s, "day": judged["day"].to_numpy(), "event_id": judged["event_id"].to_numpy(),
                "y": judged["y"].astype(int).to_numpy(),
                "m_h": p[:, 0], "m_d": p[:, 1], "m_a": p[:, 2],
                "h_h": q[:, 0], "h_d": q[:, 1], "h_a": q[:, 2],
                "b_h": base[0], "b_d": base[1], "b_a": base[2], "fit_rows": ntr, "base_rows": len(btr)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def cup_pools():
    fit = sc.pool_of
    base = lambda c, s: [c] if not (c == "UECL" and s == CUP_PERIODS["UECL"]["dev"][0]) else sc.pool_of(c)  # noqa: E731
    return fit, base


def cup_seasons():
    return {c: list(range(p["dev"][0], p["confirm"][1] + 1)) for c, p in CUP_PERIODS.items()}


# ---------------------------------------------------------------- scoring

def ll(t, who):
    p = t[[f"{who}_h", f"{who}_d", f"{who}_a"]].to_numpy(float)
    return -np.log(np.clip(p[np.arange(len(t)), t["y"].to_numpy(int)], 1e-12, 1))


def clustered(d, groups):
    d = np.asarray(d, float)
    n = len(d)
    mean = float(d.mean())
    s = pd.Series(d - mean).groupby(np.asarray(groups)).sum()
    G = len(s)
    se_ = float(np.sqrt((s ** 2).sum() * G / (G - 1)) / n) if G > 1 else None
    return {"mean": mean, "se": se_, "lo": None if se_ is None else mean - Z * se_,
            "hi": None if se_ is None else mean + Z * se_, "matches": n, "days": G}


def predicted_se(t, who="b"):
    """The dry run's standard error of mean(LL_model - LL_who), with the
    model's chances as the outcome chances, clustered by match day - three
    outcomes, scripts/power_check.predicted_se's method."""
    pm = t[["m_h", "m_d", "m_a"]].to_numpy(float)
    pb = t[[f"{who}_h", f"{who}_d", f"{who}_a"]].to_numpy(float)
    d = np.log(pb) - np.log(pm)                       # LL_model - LL_who for each outcome
    e = (pm * d).sum(axis=1)
    v = (pm * d * d).sum(axis=1) - e * e
    mean = e.mean()
    by = pd.DataFrame({"g": t["day"].to_numpy(), "v": v, "c": e - mean}).groupby("g").sum()
    return float(np.sqrt((by["v"] + by["c"] ** 2).sum()) / len(t))


def period_of(c, s, periods):
    p = periods[c]
    for name in ("dev", "confirm"):
        lo, hi = p[name]
        if lo <= s <= hi:
            return name
    return None


def summary(t, periods):
    out = {}
    for c in sorted(set(t["comp"])):
        for name in ("dev", "confirm"):
            lo, hi = periods[c][name]
            x = t[(t["comp"] == c) & t["season"].between(lo, hi)]
            if not len(x):
                out.setdefault(c, {})[name] = {"seasons": [lo, hi], "matches": 0}
                continue
            lm, lb, lh = ll(x, "m"), ll(x, "b"), ll(x, "h")
            pm = x[["m_h", "m_d", "m_a"]].to_numpy()
            cal = pd.DataFrame({"p": pm[:, 0], "y": (x["y"] == 0).astype(float)})
            cal["fifth"] = pd.qcut(cal["p"], 5, labels=False, duplicates="drop")
            out.setdefault(c, {})[name] = {
                "seasons": [lo, hi], "seasons_on_file": sorted(int(s) for s in set(x["season"])),
                "matches": int(len(x)), "model": float(lm.mean()), "base": float(lb.mean()), "home": float(lh.mean()),
                "vs_base": clustered(lm - lb, x["day"]), "vs_home": clustered(lm - lh, x["day"]),
                "acc_model": float((pm.argmax(axis=1) == x["y"].to_numpy()).mean()),
                "acc_base": float((x[["b_h", "b_d", "b_a"]].to_numpy().argmax(axis=1) == x["y"].to_numpy()).mean()),
                "rates": {k: float((x["y"] == i).mean()) for i, k in enumerate(("home", "draw", "away"))},
                "calibration_home": [{"mean_p": float(g["p"].mean()), "rate": float(g["y"].mean()), "n": int(len(g))}
                                     for _, g in cal.groupby("fifth")]}
    return out


def verdict(s):
    """Rule (b) with H beside B: below both in both periods."""
    if any(s.get(k, {}).get("matches", 0) == 0 for k in ("dev", "confirm")):
        return {"pass": False, "why": "a period has no judged match"}
    ok = all(s[k]["model"] < s[k]["base"] and s[k]["model"] < s[k]["home"] for k in ("dev", "confirm"))
    return {"pass": ok, "why": None if ok else "the model did not beat both baselines in both periods"}


# ---------------------------------------------------------------- dry run

def dry_run():
    t0 = time.time()
    games, _ = load()
    out = {"cups": {}, "leagues": {}}
    res, _ = se.walk(games, *DRY_CANDIDATE)
    fit, base = cup_pools()
    t = predictions(games, res, sc.CUPS, fit, base, cup_seasons())
    for c in sc.CUPS:
        for name, (lo, hi) in ((k, CUP_PERIODS[c][k]) for k in ("dev", "confirm")):
            x = t[(t["comp"] == c) & t["season"].between(lo, hi)] if len(t) else t
            if len(x):
                s = predicted_se(x)
                out["cups"][f"{c} {name} {lo}-{hi}"] = {"matches": int(len(x)), "days": int(x["day"].nunique()),
                                                         "seasons": sorted(int(v) for v in set(x["season"])),
                                                         "predicted_se": s, "mde": (Z + POWER_Z) * s}
            else:
                out["cups"][f"{c} {name} {lo}-{hi}"] = {"matches": 0}
    per = league_periods(games)
    for c, p in per.items():
        if "short" in p:
            out["leagues"][c] = p
            continue
        seasons = {c: p["dev_seasons"] + p["confirm_seasons"]}
        tl = predictions(games, res, [c], lambda x: [x], lambda x, s: [x], seasons)
        for name in ("dev", "confirm"):
            lo, hi = p[name]
            x = tl[tl["season"].between(lo, hi)]
            s = predicted_se(x) if len(x) else None
            out["leagues"][f"{c} {name} {lo}-{hi}"] = {"matches": int(len(x)), "predicted_se": s,
                                                        "mde": None if s is None else (Z + POWER_Z) * s}
    out["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(out, indent=1, default=str))
    return out


# ---------------------------------------------------------------- the run

def run():
    t0 = time.time()
    games, rows = load()
    fit, base = cup_pools()
    seasons = cup_seasons()
    dev_ll, tables = {}, {}
    for cand in CANDIDATES:
        res, _ = se.walk(games, *cand)
        t = predictions(games, res, sc.CUPS, fit, base, seasons)
        dev = t[[period_of(c, s, CUP_PERIODS) == "dev" for c, s in zip(t["comp"], t["season"])]]
        dev_ll[f"k_league {cand[0]:g}, unknown_l {cand[1]:g}"] = float(ll(dev, "m").mean())
        tables[cand] = (t, res)
    best = min(CANDIDATES, key=lambda c: dev_ll[f"k_league {c[0]:g}, unknown_l {c[1]:g}"])
    t, res = tables[best]
    cups = summary(t, CUP_PERIODS)
    for c in sc.CUPS:
        if c in cups:
            cups[c]["verdict"] = verdict(cups[c])
        else:
            cups[c] = {"verdict": {"pass": False, "why": "no judged match on file"}}
    # what was left out of the cups' main stage: no 90-minute score
    g = games[games["comp"].isin(sc.CUPS)]
    left = {c: int(((g["comp"] == c) & g["main"].astype(bool) & g["y"].isna() & g["final"].astype(bool)).sum())
            for c in sc.CUPS}
    per = league_periods(games)
    leagues = {}
    for c, p in per.items():
        if "short" in p:
            leagues[c] = {"verdict": {"pass": False, "why": p["short"]}, "seasons_on_file": p["seasons"]}
            continue
        tl = predictions(games, res, [c], lambda x: [x], lambda x, s: [x],
                         {c: p["dev_seasons"] + p["confirm_seasons"]})
        s = summary(tl, {c: p}).get(c, {})
        s["periods"] = {"warm": p["warm"], "dev": list(p["dev"]), "confirm": list(p["confirm"])}
        s["seasons_on_file"] = p["seasons"]
        s["verdict"] = verdict(s)
        leagues[c] = s
    return {"ran_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "candidates_dev_log_loss": dev_ll, "chosen": {"k_league": best[0], "unknown_l": best[1]},
            "cups": cups, "cups_left_out_no_90_minute_score": left, "leagues": leagues,
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args(argv)
    if a.dry_run:
        dry_run()
        return 0
    if a.register:
        print(json.dumps(check_plan(register=True), indent=1))
        return 0
    stored = check_plan()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: the test has been run; it is never run twice")
    out = run()
    out["plan_sha256"] = stored["sha256"]
    out["registered_at"] = stored["registered_at"]
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("chosen", "candidates_dev_log_loss")}, indent=1))
    for kind in ("cups", "leagues"):
        for c, v in out[kind].items():
            print(c, v.get("verdict"), {k: (v[k].get("model"), v[k].get("base"), v[k].get("home"), v[k].get("matches"))
                                        for k in ("dev", "confirm") if k in v})
    return 0


if __name__ == "__main__":
    sys.exit(main())
