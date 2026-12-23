"""The player's own injury tag, for the rushing-yards model (OWN). Shipped by
experiments/own_injury_test.py (B1-08 with C1-08; pre-registered, run once
on 2026-12-23: rushing MAE -0.009 yards over 2014-2026, every period
better; -0.75 yards after a missed practice). It failed for touchdowns and
receiving yards, so only nfl_props' rushing ridge reads it. This module
computes exactly that test's features; tests/test_nfl_shipped_features.py
requires the same values on every row.

THE TAG, read before kickoff from nflverse's final injury report for the
game's (season, week, team) - team codes OAK, SD, STL read as LV, LAC, LA;
where a player has more than one line, the most severe status and the
least practice count:
  inj_q     1 if his status is Questionable
  inj_d     1 if it is Doubtful or Out (he was not expected to play)
  inj_dnp   1 if his final practice status is "Did Not Participate" or
            "Out (Definitely Will Not Play)"
  inj_lp    1 if it is "Limited Participation"
A player not on the report reads 0 for all four.
"""

import numpy as np
import pandas as pd

import nfl_vacated as nv

OWN = ["inj_q", "inj_d", "inj_dnp", "inj_lp"]
SEVERITY = {"Out": 4, "Doubtful": 3, "Questionable": 2, "Probable": 1}
DNP = ("Did Not Participate In Practice", "Out (Definitely Will Not Play)")
LP = ("Limited Participation in Practice",)
KEY = ["season", "week", "team", "gsis_id"]


def report_lines(injuries):
    """One line per (season, week, team, gsis_id) with OWN."""
    if injuries is None or not len(injuries):
        return pd.DataFrame(columns=KEY + OWN)
    i = injuries.dropna(subset=["gsis_id"]).copy()
    i["team"] = i["team"].replace(nv.TEAM_CODES)
    i["sev"] = i["report_status"].map(SEVERITY).fillna(0)
    i["practice"] = np.select([i["practice_status"].isin(DNP), i["practice_status"].isin(LP)], [2, 1], 0)
    g = i.groupby(KEY, as_index=False).agg(sev=("sev", "max"), practice=("practice", "max"))
    g["inj_q"] = (g["sev"] == 2).astype(float)
    g["inj_d"] = (g["sev"] >= 3).astype(float)
    g["inj_dnp"] = (g["practice"] == 2).astype(float)
    g["inj_lp"] = (g["practice"] == 1).astype(float)
    g["season"] = g["season"].astype(int)
    g["week"] = g["week"].astype(int)
    return g[KEY + OWN]


def add_own(frame, lines):
    """`frame` (season, week, team, gsis_id) with OWN, 0 where unlisted."""
    f = frame.merge(lines[KEY + OWN], on=KEY, how="left", validate="many_to_one")
    for c in OWN:
        f[c] = f[c].astype(float).fillna(0.0)
    return f


def tags_for(injuries, season, week, team):
    """{gsis_id: [inj_q, inj_d, inj_dnp, inj_lp]} of one team's report for
    a game still to come."""
    if injuries is None or not len(injuries):
        return {}
    i = injuries[(injuries["season"] == season) & (injuries["week"] == week)]
    lines = report_lines(i)
    lines = lines[lines["team"] == team]
    return {g: [float(v) for v in vals] for g, *vals in zip(lines["gsis_id"], *(lines[c] for c in OWN))}
