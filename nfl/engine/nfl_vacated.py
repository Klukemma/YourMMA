"""Who else is out: the carries and targets of teammates listed Out or
Doubtful, for the touchdown model (VAC_TD) and the rushing and receiving
yards models (VAC_YARDS). Shipped by experiments/vacated_usage_test.py
(pre-registered, run once on 2026-12-20: every period better for all three -
touchdowns -0.00036 log loss per player-game, rushing -0.11 and receiving
-0.05 yards of mean absolute error, 2014-2026; far more where a large share
is out). This module computes exactly that test's features;
tests/test_nfl_vacated.py requires the same values on every row.

THE OUT LIST. For a team's game in week W of season S: the team's players
whose status on nflverse's injury report for (S, W, team) is Out or
Doubtful (team codes OAK, SD and STL read as LV, LAC and LA). A listed
player counts only if his last game was for this team, in season S or
S - 1. His carry and target shares are nfl_td's (ew_carry_share,
ew_target_share, as he carries them into the game), each weighted by
0.75^k, k = the team's games since his last game for it: the part of his
absence his teammates' own weighted shares have not yet taken in (0.75 =
1 - nfl_td's decay). nfl_td.build_base_with_state() and nfl_td.listed_for()
make the list (listed rows: game_id, team, gsis_id, position, car, tgt, k).

THE FEATURES, for a player i of that team-game, left out of his own sums
when he is listed himself:
  vac_car, vac_tgt          the weighted shares summed over the out list
  vac_car_pos, vac_tgt_pos  the same over the listed players at i's position
  adj_car = min(1, i's carry share / max(1 - vac_car, 0.2)); adj_tgt the same
  touchdowns  xtd_vac = implied / 7 x (0.34 adj_car + 0.66 adj_tgt),
              log_xtd_vac = log(xtd_vac + 0.01)
  yards       x_rush_vac = implied x adj_car, x_rec_vac = implied x adj_tgt
with i's own shares as his model carries them (nfl_td's or nfl_props').

Players on injured reserve are not on the injury report and are not counted;
their teammates' own weighted shares take their absence in over the games
that follow.
"""

import numpy as np

OUT_STATUSES = ("Out", "Doubtful")
TEAM_CODES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
MIN_DENOM = 0.2
POINTS_PER_TD = 7.0      # nfl_td.POINTS_PER_TD
RUSH_TD_SHARE = 0.34     # nfl_td.RUSH_TD_SHARE
VAC_SUMS = ["vac_car", "vac_tgt", "vac_car_pos", "vac_tgt_pos"]
VAC_TD = VAC_SUMS + ["xtd_vac", "log_xtd_vac"]
VAC_YARDS = VAC_SUMS + ["x_rush_vac", "x_rec_vac"]
LISTED_COLUMNS = ["game_id", "team", "gsis_id", "position", "car", "tgt", "k"]


def out_lists(injuries):
    """{(season, week, team): [gsis ids listed Out or Doubtful]}."""
    if injuries is None or not len(injuries):
        return {}
    i = injuries[injuries["report_status"].isin(OUT_STATUSES)].dropna(subset=["gsis_id"])
    team = i["team"].replace(TEAM_CODES)
    out = {}
    for key, g in zip(zip(i["season"].astype(int), i["week"].astype(int), team), i["gsis_id"]):
        lst = out.setdefault(key, [])
        if g not in lst:
            lst.append(g)
    return out


def entry(game_id, team, gsis, player, team_games, season, decay):
    """The listed row of one out-list player, or None when he does not
    count: no game on record, his last game for another team, or before
    season - 1. `player` is nfl_td's _Player; `team_games` the team's games
    folded so far."""
    if player is None or player.team != team or player.season is None or player.season < season - 1:
        return None
    k = team_games - player.last_team_game
    w = (1 - decay) ** k
    return (game_id, team, gsis, player.position, w * player.share[0], w * player.share[1], k)


def add_vacated(frame, listed, kind):
    """`frame` (columns game_id, team, gsis_id, position, ew_carry_share,
    ew_target_share, implied) with VAC_TD (kind 'td') or VAC_YARDS (kind
    'yards'). `listed`: the out list's rows (LISTED_COLUMNS)."""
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
        f[c] = f[c].astype(float).fillna(0.0)     # an empty list arrives untyped
    f["vac_car"] -= f["own_car"]
    f["vac_tgt"] -= f["own_tgt"]
    f["vac_car_pos"] -= f["own_car"]
    f["vac_tgt_pos"] -= f["own_tgt"]
    for c in VAC_SUMS:
        f[c] = f[c].clip(lower=0.0)
    adj_car = (f["ew_carry_share"] / np.maximum(1 - f["vac_car"], MIN_DENOM)).clip(upper=1.0)
    adj_tgt = (f["ew_target_share"] / np.maximum(1 - f["vac_tgt"], MIN_DENOM)).clip(upper=1.0)
    if kind == "td":
        f["xtd_vac"] = f["implied"] / POINTS_PER_TD * (RUSH_TD_SHARE * adj_car + (1 - RUSH_TD_SHARE) * adj_tgt)
        f["log_xtd_vac"] = np.log(f["xtd_vac"] + 0.01)
    else:
        f["x_rush_vac"] = f["implied"] * adj_car
        f["x_rec_vac"] = f["implied"] * adj_tgt
    return f.drop(columns=["own_car", "own_tgt"])
