"""Last-game snap signals (LAST): injury exits and role changes, read by
the touchdown model and the rushing and receiving yards models. Shipped by
experiments/last_game_test.py (B1-09; pre-registered, run once on
2026-12-23: touchdown log loss -0.00027, rushing MAE -0.071 yards,
receiving -0.045 yards over 2014-2026, every period better in all three).
This module computes exactly that test's features;
tests/test_nfl_shipped_features.py requires the same values on every row.

For a player's row in a game, read from his last game before it (the last
game in which he has a line - a snap or a box-score stat - for any team,
in a played game, in nfl_td's order):
  l1_snap      his offence snap share in that game; where that line has no
               snap count, or there is no earlier game, his weighted snap
               share as this row carries it (ew_snap_pct)
  partial_last 1 if that line has a snap count and l1_snap is under half
               his weighted snap share as nfl_td carried it INTO that game
               (ew_snap_pct on nfl_td's row of that game, which must exist
               and be above 0); else 0
  l1_d_car     his carries / his team's carries in that game (0 when the
               team had none), less his weighted carry share as this row's
               model carries it (ew_carry_share); 0 with no earlier game
  l1_d_tgt     the same for targets (ew_target_share)
"""

import numpy as np
import pandas as pd

LAST = ["l1_snap", "partial_last", "l1_d_car", "l1_d_tgt"]
PARTIAL = 0.5


def table(games, lines, td_frame):
    """(rows, latest): rows {(game_id, gsis_id): (l1 pct or NaN, l1 carry
    share, l1 target share, ew snap carried into that game or NaN)} for
    every line a player has, from his previous line in a played game;
    latest {gsis_id: the same} from his last line in a played game - what
    a game still to be played reads. `td_frame` is nfl_td's (ew_snap_pct
    of each row)."""
    played = games[games["played"].astype(bool)]
    order = {g: i for i, g in enumerate(games["game_id"])}
    ln = lines[lines["game_id"].isin(set(games["game_id"]))].copy()
    ln["order"] = ln["game_id"].map(order)
    tot = ln[ln["game_id"].isin(set(played["game_id"]))].groupby(["game_id", "team"])[["carries", "targets"]].sum()
    ln = ln.join(tot.rename(columns={"carries": "tc", "targets": "tt"}), on=["game_id", "team"])
    ln["car_sh"] = np.where(ln["tc"] > 0, ln["carries"] / ln["tc"].where(ln["tc"] > 0, 1), 0.0)
    ln["tgt_sh"] = np.where(ln["tt"] > 0, ln["targets"] / ln["tt"].where(ln["tt"] > 0, 1), 0.0)
    ln["pct"] = np.where(ln["in_snaps"].astype(bool), ln["offense_pct"].astype(float), np.nan)
    ew_in = td_frame.set_index(["game_id", "gsis_id"])["ew_snap_pct"]
    ew_in = ew_in[~ew_in.index.duplicated()]
    ln["ew_in"] = pd.MultiIndex.from_frame(ln[["game_id", "gsis_id"]]).map(ew_in.to_dict().get)
    ln = ln.sort_values(["order"], kind="mergesort")
    out, last = {}, {}
    folded = set(played["game_id"])
    for gid, j, pct, cs, ts, ew in zip(ln["game_id"], ln["gsis_id"], ln["pct"], ln["car_sh"], ln["tgt_sh"],
                                       ln["ew_in"]):
        if j in last:
            out[(gid, j)] = last[j]
        if gid in folded:
            last[j] = (pct, cs if cs == cs else 0.0, ts if ts == ts else 0.0,
                       float(ew) if ew is not None and ew == ew else np.nan)
    return out, last


def add_last(frame, rows):
    """`frame` (with game_id, gsis_id, ew_snap_pct, ew_carry_share,
    ew_target_share) with LAST, read from `rows` (table()'s first part)."""
    f = frame.copy()
    got = [rows.get(k) for k in zip(f["game_id"], f["gsis_id"])]
    has = np.array([r is not None for r in got], dtype=bool)
    pct = np.array([r[0] if r is not None else np.nan for r in got], dtype=float)
    car = np.array([r[1] if r is not None else np.nan for r in got], dtype=float)
    tgt = np.array([r[2] if r is not None else np.nan for r in got], dtype=float)
    ew_in = np.array([r[3] if r is not None else np.nan for r in got], dtype=float)
    snapped = has & np.isfinite(pct)
    f["l1_snap"] = np.where(snapped, pct, f["ew_snap_pct"].astype(float))
    f["partial_last"] = (snapped & np.isfinite(ew_in) & (np.nan_to_num(ew_in) > 0)
                         & (np.nan_to_num(pct) < PARTIAL * np.nan_to_num(ew_in))).astype(float)
    f["l1_d_car"] = np.where(has, car - f["ew_carry_share"].astype(float), 0.0)
    f["l1_d_tgt"] = np.where(has, tgt - f["ew_target_share"].astype(float), 0.0)
    return f


def add_live(frame, latest):
    """`frame`'s live rows with LAST, each read from the player's last line
    in a played game (table()'s `latest`)."""
    rows = {(g, j): latest[j] for g, j in zip(frame["game_id"], frame["gsis_id"]) if j in latest}
    return add_last(frame, rows)
