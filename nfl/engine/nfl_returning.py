"""Returning teammates, the reverse of "who else is out", for the rushing-
yards model (RET_YARDS). Shipped by experiments/returning_test.py (B1-06;
pre-registered, run once on 2026-12-23: rushing MAE -0.025 yards over
2014-2026, every period better; -1.2 yards where a large share returned).
It failed for touchdowns and receiving yards, so only nfl_props' rushing
ridge reads it. This module computes exactly that test's features;
tests/test_nfl_shipped_features.py requires the same values on every row.

WHO COUNTS AS RETURNING. A teammate j whose last game was for this team,
in season S or S - 1, who missed the team's last k >= 1 games (nfl_vacated's
k), with a sign before kickoff that he is back: (A) he is on this game's
final injury report with a status other than Out or Doubtful
(Questionable, Probable or none), or (B) he was listed Out or Doubtful for
the team's previous game and is not for this one. A player cut or on
injured reserve is on no report and does not count.

THE FEATURES. j's returned share is his carry (target) share as nfl_td
carries it into the game times (1 - 0.75^k): what his teammates' weighted
shares took in while he was away. For a player i, left out of his own sums
when he is the one returning:
  ret_car, ret_tgt          the returned shares summed
  ret_car_pos, ret_tgt_pos  the same at i's position
  adj_car = min(1, i's carry share x max(1 - ret_car, 0.2) /
                   max(1 - vac_car, 0.2)); adj_tgt the same
  x_rush_ret = implied x adj_car, x_rec_ret = implied x adj_tgt
"""

import numpy as np
import pandas as pd

import nfl_vacated as nv

OUT_STATUSES = nv.OUT_STATUSES
KEEP = 0.75                      # 1 - nfl_td's decay
RET_SUMS = ["ret_car", "ret_tgt", "ret_car_pos", "ret_tgt_pos"]
RET_TD = RET_SUMS + ["xtd_ret", "log_xtd_ret"]
RET_YARDS = RET_SUMS + ["x_rush_ret", "x_rec_ret"]
RET_COLUMNS = nv.LISTED_COLUMNS + ["why"]


def _report(injuries):
    i = injuries.dropna(subset=["gsis_id"]).copy()
    i["team"] = i["team"].replace(nv.TEAM_CODES)
    i["season"] = i["season"].astype(int)
    i["week"] = i["week"].astype(int)
    return i


def return_lists(injuries, games):
    """{(season, week, team): [gsis ids]} who may be returning (A or B), and
    {(season, week, team, gsis): "A" or "B"}."""
    if injuries is None or not len(injuries):
        return {}, {}
    i = _report(injuries)
    out_now = i[i["report_status"].isin(OUT_STATUSES)]
    od = set(zip(out_now["season"], out_now["week"], out_now["team"], out_now["gsis_id"]))
    od_by = {}
    for s, w, t, j in od:
        od_by.setdefault((s, w, t), set()).add(j)
    lists, why = {}, {}
    on = i[~i["report_status"].isin(OUT_STATUSES)]
    for s, w, t, j in zip(on["season"], on["week"], on["team"], on["gsis_id"]):
        if (s, w, t, j) not in why and (s, w, t, j) not in od:
            lists.setdefault((s, w, t), []).append(j)
            why[(s, w, t, j)] = "A"
    tg = pd.concat([games[["season", "week", "kickoff", "home"]].rename(columns={"home": "team"}),
                    games[["season", "week", "kickoff", "away"]].rename(columns={"away": "team"})])
    tg = tg.sort_values(["kickoff", "team"], kind="mergesort")
    prev = tg.groupby("team")[["season", "week"]].shift()
    for s, w, t, ps, pw in zip(tg["season"], tg["week"], tg["team"], prev["season"], prev["week"]):
        if ps != ps:
            continue
        for j in sorted(od_by.get((int(ps), int(pw), t), ())):
            key = (int(s), int(w), t, j)
            if key in od or key in why:
                continue
            lists.setdefault((int(s), int(w), t), []).append(j)
            why[key] = "B"
    return lists, why


def returned(listed, games=None, why=None):
    """nfl_vacated listed rows (car, tgt = 0.75^k x share) -> the returning
    rows: k >= 1, car and tgt each the share times (1 - 0.75^k), and `why`
    (A or B) where `why` and `games` are given."""
    r = listed[listed["k"] >= 1].copy()
    w = KEEP ** r["k"].astype(float)
    r["car"] = r["car"] / w * (1 - w)
    r["tgt"] = r["tgt"] / w * (1 - w)
    if why is not None and games is not None and len(r):
        g = games.set_index("game_id")
        key = zip(r["game_id"].map(g["season"]).astype(int), r["game_id"].map(g["week"]).astype(int),
                  r["team"], r["gsis_id"])
        r["why"] = [why.get(k) for k in key]
    elif "why" not in r:
        r["why"] = None
    return r.reset_index(drop=True)


def returning(games, lines, injuries):
    """Every team-game's returning rows (RET_COLUMNS), from nfl_td's pass
    over `lines` (nfl_td.player_lines(), or nfl_props.prop_lines())."""
    import nfl_td as nt
    lists, why = return_lists(injuries, games)
    listed = nt.build_base_with_state(games, lines, outs=lists)[1]["listed"]
    return returned(listed, games, why)


def ids_for(injuries, games, game_id, team):
    """The gsis ids who may be returning for `team` in an upcoming game
    (the (A) and (B) lists of its season, week and team)."""
    g = games.set_index("game_id")
    if game_id not in g.index or injuries is None or not len(injuries):
        return []
    s, w = int(g.loc[game_id, "season"]), int(g.loc[game_id, "week"])
    i = _report(injuries)
    i = i[(i["team"] == team) & (((i["season"] == s) & (i["week"] == w)) | (i["season"] >= s - 1))]
    mine = games[(games["home"] == team) | (games["away"] == team)].sort_values("kickoff", kind="mergesort")
    mine = mine[mine["kickoff"] <= g.loc[game_id, "kickoff"]]
    lists, _ = return_lists(i, mine)
    return lists.get((s, w, team), [])


def add_returning(frame, ret, kind):
    """`frame` (with game_id, team, gsis_id, position, ew_carry_share,
    ew_target_share, implied and nfl_vacated's vac_car, vac_tgt) with
    RET_TD (kind 'td') or RET_YARDS (kind 'yards')."""
    f = frame.copy()
    team = ret.groupby(["game_id", "team"])[["car", "tgt"]].sum().rename(
        columns={"car": "ret_car", "tgt": "ret_tgt"}).reset_index()
    pos = ret.groupby(["game_id", "team", "position"])[["car", "tgt"]].sum().rename(
        columns={"car": "ret_car_pos", "tgt": "ret_tgt_pos"}).reset_index()
    own = ret[["game_id", "gsis_id", "car", "tgt"]].rename(columns={"car": "own_car", "tgt": "own_tgt"})
    f = f.merge(team, on=["game_id", "team"], how="left", validate="many_to_one")
    f = f.merge(pos, on=["game_id", "team", "position"], how="left", validate="many_to_one")
    f = f.merge(own, on=["game_id", "gsis_id"], how="left", validate="many_to_one")
    for c in RET_SUMS + ["own_car", "own_tgt"]:
        f[c] = f[c].astype(float).fillna(0.0)
    f["ret_car"] -= f["own_car"]
    f["ret_tgt"] -= f["own_tgt"]
    f["ret_car_pos"] -= f["own_car"]
    f["ret_tgt_pos"] -= f["own_tgt"]
    for c in RET_SUMS:
        f[c] = f[c].clip(lower=0.0)
    m = nv.MIN_DENOM
    adj_car = (f["ew_carry_share"] * np.maximum(1 - f["ret_car"], m) / np.maximum(1 - f["vac_car"], m)).clip(upper=1.0)
    adj_tgt = (f["ew_target_share"] * np.maximum(1 - f["ret_tgt"], m) / np.maximum(1 - f["vac_tgt"], m)).clip(upper=1.0)
    if kind == "td":
        f["xtd_ret"] = f["implied"] / nv.POINTS_PER_TD * (nv.RUSH_TD_SHARE * adj_car + (1 - nv.RUSH_TD_SHARE) * adj_tgt)
        f["log_xtd_ret"] = np.log(f["xtd_ret"] + 0.01)
    else:
        f["x_rush_ret"] = f["implied"] * adj_car
        f["x_rec_ret"] = f["implied"] * adj_tgt
    return f.drop(columns=["own_car", "own_tgt"])
