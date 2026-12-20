"""Who else is out: vacated carries and targets in the touchdown and yards
models. One pre-registered test, run once.

PRE-REGISTERED PLAN - written 2026-12-20, before this file computed anything
that reads a touchdown or a yard on any row with these features.

  The question. When a team's players are listed Out or Doubtful for a
  game, their carries and targets go to someone. Does knowing that, added
  to the touchdown and yards models, predict better than they do now?

  What was seen before. No vacated-usage feature has been built or scored
  in this repository (nfl_td and nfl_props both say they do not know who
  else is out). nflverse's injury reports from 2009 were fetched on
  2026-12-20 (nfl.yml mode sync-injuries), and only their coverage was read
  before this plan: about 4 in 5 team-games have someone listed Out or
  Doubtful. Nothing below was tuned.

  The features, read before kickoff. For a team's game in week W of season
  S, the OUT LIST is the team's players whose status on nflverse's injury
  report for (S, W, team) is Out or Doubtful - the final report, published
  before the game (team codes OAK, SD and STL read as LV, LAC and LA). A
  listed player counts only if his last game was for this team, in season S
  or S - 1. His carry and target shares are nfl_td's (ew_carry_share and
  ew_target_share as he carries them into this game), each weighted by
  0.75^k, k = the team's games since his last game for it: the part of his
  absence his teammates' own weighted shares have not yet taken in (0.75 =
  1 - nfl_td's decay of 0.25). For a player i in that team-game (left out
  of his own sums when he is listed himself):
    vac_car, vac_tgt          the weighted shares summed over the out list
    vac_car_pos, vac_tgt_pos  the same over the listed players at i's position
    adj_car = min(1, i's carry share / max(1 - vac_car, 0.2)); adj_tgt the same
  with i's shares as his own model carries them (nfl_td's for touchdowns,
  nfl_props' for yards; both decay 0.25). The touchdown model adds the four
  sums, xtd_vac = implied / 7 x (0.34 adj_car + 0.66 adj_tgt) (nfl_td's
  POINTS_PER_TD and RUSH_TD_SHARE) and log_xtd_vac = log(xtd_vac + 0.01).
  The yards models add the four sums, x_rush_vac = implied x adj_car and
  x_rec_vac = implied x adj_tgt (nfl_props' x_rush and x_rec, adjusted).

  The candidates, a family of three, each against its own baseline:
    T  touchdowns  Baseline: nfl_td.FEATURES + coach_td.COACH_FEATURES with
                   nfl_td's learner, the set redzone_td_test.py ships. It
                   must reproduce that test's 2020-2026 rows (same count)
                   and pooled log loss (to 1e-9), read from
                   redzone_td_test.json, or nothing is scored. Measure: per
                   player-game log loss.
    R  rushing     Baseline: nfl_props' shipped ridge for rushing yards,
                   refitted here; it must equal nfl_props.walk_forward's
                   rush_ridge on every row to 1e-6, or nothing is scored.
                   Measure: per player-game absolute error, on the rows
                   nfl_props measures rushing on.
    C  receiving   The same for receiving yards (rec_ridge).
  Candidate = the baseline's columns plus the features above, the same
  learner, the same walk-forward: season S fitted on 2013 to S - 1. The
  out players' shares come from a pass over the schedule that copies
  nfl_td's; it must give every row's own ew_carry_share and
  ew_target_share exactly (to 1e-12), or nothing is scored.

  The rows. Seasons 2014-2026, kickoff before 2026-12-20T00:00Z,
  labelled. The input files are hashed into
  vacated_usage_test_plan.sha256 at registration and main() refuses to
  run if any has moved.

  The rule, for each candidate: candidate minus baseline per row, its mean
  and its standard error clustered by game. It passes only if BOTH:
    (a) pooled 2014-2026: mean + z x SE(game) < 0, z = 2.3940, the
        two-sided 1 - 0.05/3 normal quantile (the family of three);
    (b) the mean is <= 0 in each of 2014-2019, 2020-2025 and 2026 alone.
  Each candidate that passes ships into its own model, in a separate change
  that reproduces this test's features on the same rows. This test changes
  nothing live.

  Secondary, reported and never a reason to ship: each season's mean, by
  position, the rows where the out list held 0.2 or more of the player's
  position's shares (vac_car_pos + vac_tgt_pos >= 0.2), each team-game's top
  three (T) and the share of games over the projection (R, C).

  One run. The result file is never overwritten.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in vacated_usage_test_plan.sha256 and main() refuses
to run if it moves.

  * Registered 60b0320, 2026-12-20T16:48:55Z (sha256 347e7b14e49e...),
    committed and pushed before the run.
  * The run, once, 2026-12-20 (vacated_usage_test.json, 26 s). Every check
    held: the copied pass gave every row's own shares exactly (gap 0.0);
    the touchdown baseline gave redzone_td_test's 46,350 rows and its log
    loss to 5e-15; the rushing and receiving baselines equalled
    nfl_props.walk_forward (gap 0.0). 6,199 out-list players were counted;
    about half of all team-games had at least one.
  * ALL THREE PASS, every part negative:
      T touchdowns  log loss -0.00036 per player-game (SE 0.00008, bound
                    -0.00017); 2014-19 -0.00015, 2020-25 -0.00059, 2026
                    -0.00010. 84,386 rows.
      R rushing     MAE -0.11 yards (17.62 -> 17.51; SE 0.018, bound
                    -0.067); 2014-19 -0.07, 2020-25 -0.14, 2026 -0.18.
      C receiving   MAE -0.05 yards (18.92 -> 18.87; SE 0.011, bound
                    -0.023); -0.050, -0.050, -0.051.
    VERDICT: T, R and C ship, each into its own model.
  * Small on average, because most rows have no one relevant out. Where the
    out list held 0.2 or more of the player's position's shares the gain
    is far larger: touchdowns -0.0085 log loss (3,060 rows), rushing -1.5
    yards (1,459), receiving -0.5 yards (1,935). The top three per
    team-game scored 34.57% against 34.53%. One season of thirteen was
    worse for T (2014), and one for C (2018); none for R. Fullbacks were
    slightly worse for T (+0.00035, 3,307 rows), receivers for R (+0.009
    yards, 917 rows).
  * Shipping is a separate change (nfl_td and nfl_props live), as the
    plan says.

    python nfl/engine/experiments/vacated_usage_test.py
"""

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
sys.path.insert(0, str(ENGINE / "experiments"))

import coach_td as ct      # noqa: E402
import nfl_approach as na  # noqa: E402
import nfl_data as nd      # noqa: E402
import nfl_props as npr    # noqa: E402
import nfl_td as td        # noqa: E402

PLAN_FILE = Path(__file__).with_name("vacated_usage_test_plan.sha256")
OUT = Path(__file__).with_suffix(".json")
REDZONE = Path(__file__).with_name("redzone_td_test.json")
PLAN_START, PLAN_END = "PRE-REGISTERED PLAN", "POST-REGISTRATION NOTES"
CANDIDATES = ("T", "R", "C")
SPAN = (2014, 2026)
PARTS = {"2014-2019": (2014, 2019), "2020-2025": (2020, 2025), "2026": (2026, 2026)}
REDZONE_SPAN = (2020, 2026)
CUT = pd.Timestamp("2026-12-20T00:00:00Z")
Z = 2.3940
OUT_STATUSES = ("Out", "Doubtful")
TEAM_CODES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
MIN_DENOM = 0.2
HEAVY = 0.2
YARD_STAT = {"R": "rush", "C": "rec"}
VAC_SUMS = ["vac_car", "vac_tgt", "vac_car_pos", "vac_tgt_pos"]
VAC_TD = VAC_SUMS + ["xtd_vac", "log_xtd_vac"]
VAC_YARDS = VAC_SUMS + ["x_rush_vac", "x_rec_vac"]
INPUTS = {
    "games": nd.GAMES, "player_games": nd.PLAYER_GAMES, "snaps": nd.SNAPS,
    "player_ids": nd.PLAYER_IDS, "approach": na.APPROACH, "approach_players": na.PLAYERS,
    "injuries": nd.INJURIES,
}


# ---------------------------------------------------------------- registration

def plan_text(doc=None):
    doc = __doc__ if doc is None else doc
    return doc[doc.index(PLAN_START):doc.index(PLAN_END)]


def plan_sha256(doc=None):
    return hashlib.sha256(plan_text(doc).encode()).hexdigest()


def input_hashes():
    return {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in INPUTS.items()}


def check_plan(path=PLAN_FILE):
    """Register the plan and the inputs' hashes the first time; refuse to
    run if either has moved since."""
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
    stored = {"sha256": current, "inputs": inputs,
              "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "sha256 of vacated_usage_test plan_text() and of its input files, written "
                      "before the run; main() refuses to run if either moves"}
    path.write_text(json.dumps(stored, indent=1) + "\n")
    return stored


# ---------------------------------------------------------------- the features

def out_lists(injuries):
    """{(season, week, team): [gsis ids listed Out or Doubtful]}."""
    i = injuries[injuries["report_status"].isin(OUT_STATUSES)].dropna(subset=["gsis_id"])
    team = i["team"].replace(TEAM_CODES)
    out = {}
    for key, g in zip(zip(i["season"].astype(int), i["week"].astype(int), team), i["gsis_id"]):
        lst = out.setdefault(key, [])
        if g not in lst:
            lst.append(g)
    return out


def vacated(games, lines, outs, params=td.TdParams()):
    """(listed, shares): one pass over the schedule in nfl_td's order and
    with its fold. `listed` has a row per counted out-list player per
    team-game: game_id, team, gsis_id, position, car, tgt (his shares
    weighted by (1 - decay)^k), k. `shares` has every snapped row's
    (game_id, gsis_id, ew_carry_share, ew_target_share) as this pass reads
    them before kickoff - checked against nfl_td's frame."""
    stats = lines[list(td.STATS)].to_numpy(float)
    by_game = {}
    cols = ["game_id", "gsis_id", "name", "team", "position", "offense_pct", "in_snaps"]
    for i, (gid, gsis, name, team, pos, pct, snapped) in enumerate(zip(
            *(lines[c].tolist() for c in cols))):
        by_game.setdefault(gid, []).append(
            (gsis, name, team, pos, float(pct) if snapped else np.nan, bool(snapped), i))
    keep = 1 - params.decay
    players, team_games, last_for = {}, {}, {}
    listed, shares = [], []
    for g in games.itertuples(index=False):
        game_lines = by_game.get(g.game_id)
        if not game_lines:
            continue
        for team in (g.home, g.away):
            for j in outs.get((int(g.season), int(g.week), team), ()):
                pl = players.get(j)
                if pl is None or pl.team != team or pl.season < g.season - 1:
                    continue
                k = team_games.get(team, 0) - last_for[j]
                w = keep ** k
                listed.append((g.game_id, team, j, pl.position, w * pl.share[0], w * pl.share[1], k))
        for gsis, _, team, _, _, snapped, _ in game_lines:
            if snapped and team in (g.home, g.away):
                pl = players.get(gsis)
                shares.append((g.game_id, gsis, *(pl.share if pl is not None else (0.0, 0.0))))
        if not g.played:
            continue
        totals = {}
        for _, _, team, _, _, _, i in game_lines:
            totals[team] = totals.get(team, 0.0) + stats[i, :2]
        for team in (g.home, g.away):
            team_games[team] = team_games.get(team, 0) + 1
        for gsis, name, team, pos, pct, snapped, i in game_lines:
            pl = players.get(gsis)
            if pl is None:
                pl = players[gsis] = td._Player(params.last_n)
            pl.add(g.season, name, team, pos, pct, stats[i], *totals[team], params)
            last_for[gsis] = team_games.get(team, 0)
    listed = pd.DataFrame(listed, columns=["game_id", "team", "gsis_id", "position", "car", "tgt", "k"])
    shares = pd.DataFrame(shares, columns=["game_id", "gsis_id", "ew_carry_share", "ew_target_share"])
    return listed, shares


def add_vacated(frame, listed, kind):
    """`frame` (nfl_td's, coach_td's or nfl_props') with the vacated
    columns: VAC_TD for kind 'td', VAC_YARDS for kind 'yards'."""
    f = frame.copy()
    team = listed.groupby(["game_id", "team"])[["car", "tgt"]].sum().rename(
        columns={"car": "vac_car", "tgt": "vac_tgt"}).reset_index()
    pos = listed.groupby(["game_id", "team", "position"])[["car", "tgt"]].sum().rename(
        columns={"car": "vac_car_pos", "tgt": "vac_tgt_pos"}).reset_index()
    own = listed[["game_id", "gsis_id", "car", "tgt"]].rename(columns={"car": "own_car", "tgt": "own_tgt"})
    f = f.merge(team, on=["game_id", "team"], how="left", validate="many_to_one")
    f = f.merge(pos, on=["game_id", "team", "position"], how="left", validate="many_to_one")
    f = f.merge(own, on=["game_id", "gsis_id"], how="left", validate="many_to_one")
    for c in VAC_SUMS + ["own_car", "own_tgt"]:
        f[c] = f[c].fillna(0.0)
    f["vac_car"] -= f["own_car"]
    f["vac_tgt"] -= f["own_tgt"]
    f["vac_car_pos"] -= f["own_car"]
    f["vac_tgt_pos"] -= f["own_tgt"]
    for c in VAC_SUMS:
        f[c] = f[c].clip(lower=0.0)
    adj_car = (f["ew_carry_share"] / np.maximum(1 - f["vac_car"], MIN_DENOM)).clip(upper=1.0)
    adj_tgt = (f["ew_target_share"] / np.maximum(1 - f["vac_tgt"], MIN_DENOM)).clip(upper=1.0)
    if kind == "td":
        f["xtd_vac"] = f["implied"] / td.POINTS_PER_TD * (td.RUSH_TD_SHARE * adj_car
                                                         + (1 - td.RUSH_TD_SHARE) * adj_tgt)
        f["log_xtd_vac"] = np.log(f["xtd_vac"] + 0.01)
    else:
        f["x_rush_vac"] = f["implied"] * adj_car
        f["x_rec_vac"] = f["implied"] * adj_tgt
    return f.drop(columns=["own_car", "own_tgt"])


# ---------------------------------------------------------------- measurement

def paired(d, groups):
    """Mean of the per-row differences `d`, its SE, and its SE clustered by
    `groups` (the game: rows of one game share its score)."""
    d = np.asarray(d, float)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else None
    g = pd.Series(d - mean).groupby(np.asarray(groups)).sum()
    G = len(g)
    se_c = float(math.sqrt((g ** 2).sum() * G / (G - 1)) / n) if G > 1 else None
    return {"rows": n, "games": G, "diff": mean, "se": se, "se_game": se_c}


def rule(pooled, parts):
    a = pooled["se_game"] is not None and pooled["diff"] + Z * pooled["se_game"] < 0
    b = all(p["rows"] > 0 and p["diff"] <= 0 for p in parts.values())
    upper = pooled["diff"] + Z * pooled["se_game"] if pooled["se_game"] is not None else None
    return {"pooled_upper": upper, "a": bool(a), "b": bool(b), "pass": bool(a and b)}


def _ll(p, y):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _kick(frame):
    return pd.to_datetime(frame["kickoff"], utc=True, errors="coerce")


def judge(frame, d, sel, extra=None):
    """The rule's numbers and the secondaries for one candidate. `d`: per-row
    differences (NaN outside `sel`)."""
    season = frame["season"].to_numpy()
    gid = frame["game_id"].to_numpy()
    pooled = paired(d[sel], gid[sel])
    parts = {name: paired(d[sel & (season >= lo) & (season <= hi)], gid[sel & (season >= lo) & (season <= hi)])
             for name, (lo, hi) in PARTS.items()}
    pos = frame["position"].to_numpy()
    heavy = (frame["vac_car_pos"] + frame["vac_tgt_pos"] >= HEAVY).to_numpy()
    out = {"pooled": pooled, "parts": parts, "rule": rule(pooled, parts),
           "by_season": {int(s): float(d[sel & (season == s)].mean())
                         for s in range(SPAN[0], SPAN[1] + 1) if (sel & (season == s)).any()},
           "by_position": {p: paired(d[sel & (pos == p)], gid[sel & (pos == p)])
                           for p in td.POSITIONS if (sel & (pos == p)).sum() > 1},
           "heavy_out_list": paired(d[sel & heavy], gid[sel & heavy]) if (sel & heavy).sum() > 1 else None,
           "rows_with_any_out": int((sel & (frame["vac_car"] + frame["vac_tgt"] > 0).to_numpy()).sum())}
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------- the run

def td_part(games, lines, listed, shares):
    t0 = time.time()
    _, _, approach, players = ct.load_inputs()
    base = td.build_base(games, lines)   # nfl_td.FEATURES' frame when this ran
    # the copied pass must read every row's own shares exactly as nfl_td does
    m = base[["game_id", "gsis_id", "ew_carry_share", "ew_target_share"]].merge(
        shares, on=["game_id", "gsis_id"], how="left", suffixes=("", "_pass"), validate="one_to_one")
    gap = float(np.nanmax(np.abs(np.r_[m["ew_carry_share"] - m["ew_carry_share_pass"],
                                       m["ew_target_share"] - m["ew_target_share_pass"]])))
    state_ok = bool(m["ew_carry_share_pass"].notna().all() and gap <= 1e-12)
    f = add_vacated(ct.build(games, lines, approach, players, ct.CHOSEN, base=base), listed, "td")
    base_cols = ct.FEATURE_SETS["coach"]
    cand_cols = base_cols + VAC_TD
    pb = pd.Series(np.nan, index=f.index)
    pc = pd.Series(np.nan, index=f.index)
    ok = td.labelled(f)
    for season in range(SPAN[0], SPAN[1] + 1):
        test = f["season"] == season
        train = f[ok & f["season"].between(td.TRAIN_FROM, season - 1)]
        if not test.any() or not len(train):
            continue
        pb[test] = ct._fit(train, base_cols).predict_proba(td._x(f[test], base_cols))[:, 1]
        pc[test] = ct._fit(train, cand_cols).predict_proba(td._x(f[test], cand_cols))[:, 1]
    kick = _kick(f)
    sel = (ok & f["season"].between(*SPAN) & (kick < CUT) & pb.notna() & pc.notna()).to_numpy()
    y = f["scored"].to_numpy(float)
    pbv, pcv = pb.to_numpy(float), pc.to_numpy(float)
    # the baseline is redzone_td_test's shipped coach set, rows and log loss
    rz = json.loads(REDZONE.read_text())["results"]["coach"]["pooled"]
    rz_sel = sel & f["season"].between(*REDZONE_SPAN).to_numpy()
    rz_ll = float(_ll(pbv[rz_sel], y[rz_sel]).mean())
    base_ok = bool(int(rz_sel.sum()) == rz["rows"] and abs(rz_ll - rz["new_log_loss"]) <= 1e-9)
    checks = {"state": {"ok": state_ok, "max_abs_gap": gap},
              "baseline": {"ok": base_ok, "rows": int(rz_sel.sum()), "redzone_rows": rz["rows"],
                           "log_loss": rz_ll, "redzone_log_loss": rz["new_log_loss"]}}
    if not (state_ok and base_ok):
        return {"checks": checks, "scored": False}
    d = np.full(len(f), np.nan)
    d[sel] = _ll(pcv[sel], y[sel]) - _ll(pbv[sel], y[sel])
    rows = f[sel]
    extra = {"log_loss": {"base": float(_ll(pbv[sel], y[sel]).mean()), "candidate": float(_ll(pcv[sel], y[sel]).mean())},
             "top3": {"base": td.top_picks(rows, pbv[sel], 3), "candidate": td.top_picks(rows, pcv[sel], 3)}}
    out = judge(f, d, sel, extra)
    out.update(checks=checks, scored=True, seconds=round(time.time() - t0, 1))
    return out


def yards_part(games, listed):
    t0 = time.time()
    pf = add_vacated(npr.build(games, npr.load_lines()), listed, "yards")
    stats = tuple(YARD_STAT.values())
    shipped = npr.walk_forward(pf, start=SPAN[0], end=SPAN[1], kinds=("ridge",), stats=stats)
    pb = {s: pd.Series(np.nan, index=pf.index) for s in stats}
    pc = {s: pd.Series(np.nan, index=pf.index) for s in stats}
    cols = {"base": npr.RIDGE_FEATURES, "cand": npr.RIDGE_FEATURES + VAC_YARDS}
    for season in range(SPAN[0], SPAN[1] + 1):
        in_season = pf["season"] == season
        train = pf[pf["season"].between(npr.TRAIN_FROM, season - 1)]
        train = train[npr.labelled(train)]
        if not in_season.any() or not len(train):
            continue
        for s in stats:
            test = in_season & npr.applies(pf, s)
            if not test.any():
                continue
            fit_rows = train[npr.trains_on(train, s)]
            for name, store in (("base", pb), ("cand", pc)):
                est = npr._RootRidge()
                with npr.threadpool_limits(1, user_api="openmp"):
                    est.fit(npr._x(fit_rows, cols[name]), fit_rows[npr.YARDS[s]].to_numpy(float))
                store[s][test] = npr.PropModel(s, "ridge", est, list(cols[name]), len(fit_rows)).predict(pf[test])
    kick = _kick(pf)
    out = {}
    for cand, s in YARD_STAT.items():
        q = shipped[f"{s}_ridge"]
        both = q.notna() | pb[s].notna()
        gap = float(np.nanmax(np.abs((pb[s] - q)[both].to_numpy(float)))) if both.any() else float("nan")
        base_ok = bool((q.notna() == pb[s].notna()).all() and gap <= 1e-6)
        checks = {"baseline": {"ok": base_ok, "max_abs_gap": gap}}
        if not base_ok:
            out[cand] = {"checks": checks, "scored": False}
            continue
        sel = (npr.labelled(pf) & npr.measured(pf, s) & pf["season"].between(*SPAN) & (kick < CUT)
               & pb[s].notna() & pc[s].notna()).to_numpy()
        actual = pf[npr.YARDS[s]].to_numpy(float)
        bv, cv = pb[s].to_numpy(float), pc[s].to_numpy(float)
        d = np.full(len(pf), np.nan)
        d[sel] = np.abs(cv[sel] - actual[sel]) - np.abs(bv[sel] - actual[sel])
        extra = {"mae": {"base": float(np.abs(bv[sel] - actual[sel]).mean()),
                         "candidate": float(np.abs(cv[sel] - actual[sel]).mean())},
                 "over": {"base": float((actual[sel] > bv[sel]).mean()),
                          "candidate": float((actual[sel] > cv[sel]).mean())}}
        r = judge(pf, d, sel, extra)
        r.update(checks=checks, scored=True)
        out[cand] = r
    out["seconds"] = round(time.time() - t0, 1)
    return out


def coverage(games, listed):
    """Share of team-games (2014-2026, before the cut) with someone counted
    on the out list, by season."""
    g = games[games["season"].between(*SPAN) & (pd.to_datetime(games["kickoff"], utc=True) < CUT)
              & games["played"]]
    tg = pd.concat([g[["game_id", "season", "home"]].rename(columns={"home": "team"}),
                    g[["game_id", "season", "away"]].rename(columns={"away": "team"})])
    have = set(zip(listed["game_id"], listed["team"]))
    tg["counted"] = [k in have for k in zip(tg["game_id"], tg["team"])]
    return {int(s): float(v) for s, v in tg.groupby("season")["counted"].mean().items()}


def run():
    t0 = time.time()
    games = nd.load_games()
    lines = td.load_lines()
    listed, shares = vacated(games, lines, out_lists(nd.load_injuries()))
    result = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "z": Z, "cut": str(CUT), "features": {"T": VAC_TD, "R": VAC_YARDS, "C": VAC_YARDS},
              "counted_out_players": int(len(listed)), "coverage_by_season": coverage(games, listed),
              "k_distribution": {str(k): int(n) for k, n in listed["k"].clip(upper=5).value_counts().sort_index().items()}}
    result["T"] = td_part(games, lines, listed, shares)
    result.update(yards_part(games, listed))
    passed = [c for c in CANDIDATES if (result.get(c) or {}).get("scored") and result[c]["rule"]["pass"]]
    result["verdict"] = {"ship": passed,
                         "not_scored": [c for c in CANDIDATES if not (result.get(c) or {}).get("scored")]}
    result["seconds"] = round(time.time() - t0, 1)
    return result


def main(argv=None):
    if OUT.exists():
        print(f"{OUT.name} already holds the registered run's result; nothing run.")
        return 1
    registered = check_plan()
    print(f"plan sha256 {registered['sha256'][:12]} registered {registered['registered_at']}")
    result = run()
    result.update(plan_sha256=registered["sha256"], plan_registered_at=registered["registered_at"],
                  inputs=registered["inputs"], plan=plan_text())
    if OUT.exists():
        raise SystemExit(f"{OUT.name} appeared during the run; not overwritten")
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    for c in CANDIDATES:
        r = result.get(c) or {}
        if not r.get("scored"):
            print(f"  {c}: not scored {r.get('checks')}")
            continue
        p = r["pooled"]
        print(f"  {c}: pooled {p['diff']:+.6f} (SE {p['se_game']:.6f}, upper {r['rule']['pooled_upper']:+.6f}) "
              + " ".join(f"{k} {v['diff']:+.6f}" for k, v in r["parts"].items())
              + f"  a={r['rule']['a']} b={r['rule']['b']}")
    print(f"\nVERDICT: {json.dumps(result['verdict'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
