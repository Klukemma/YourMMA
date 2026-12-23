"""B1-14 step 0: the stability gate for defence target funnels, reading
targets only (no yards outcome).

The approver's gate: across 2014-2019, a defence's share of targets allowed
to tight ends (or to running backs) over the first half of its regular-
season games must correlate at least 0.3 with the second half, across
team-seasons, for TE or for RB; else B1-14 is dropped. Targets are the
box-score targets of the offence's players (nfl_data.load_player_games),
by their box-score position (RB includes FB), in regular-season games;
each half's share is its targets to the position over all its targets.
WR is reported beside them.

Result (funnel_gate.json, 2026-12-23, 192 team-seasons): TE r = 0.13, RB
r = 0.21 (WR 0.37, not a gate position). Neither reaches 0.3, so B1-14 is
DROPPED here: a defence's tight-end or running-back target share in one
half of a season says little about the other half. No feature was built.

    python nfl/engine/experiments/funnel_gate.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nfl_data as nd  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
SPAN = (2014, 2019)
GATE = 0.3


def gate():
    pg = nd.load_player_games()
    pg = pg[(pg["season"].between(*SPAN)) & (pg["season_type"] == "REG")].copy()
    pg["pos"] = pg["position"].replace({"FB": "RB"})
    games = nd.load_games().set_index("game_id")
    pg["kickoff"] = pg["game_id"].map(games["kickoff"])
    by = pg.groupby(["season", "opponent_team", "game_id", "kickoff", "pos"])["targets"].sum().unstack("pos", fill_value=0)
    by = by.reset_index().sort_values(["season", "opponent_team", "kickoff"])
    by["n"] = by.groupby(["season", "opponent_team"]).cumcount()
    by["games"] = by.groupby(["season", "opponent_team"])["n"].transform("size")
    by["half"] = np.where(by["n"] < by["games"] / 2, "first", "second")
    cols = [c for c in ("RB", "TE", "WR") if c in by]
    by["all"] = by[[c for c in by.columns if c in ("QB", "RB", "TE", "WR")]].sum(axis=1)
    h = by.groupby(["season", "opponent_team", "half"])[cols + ["all"]].sum()
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "span": list(SPAN),
           "gate": GATE, "r": {}}
    for c in cols:
        share = (h[c] / h["all"]).unstack("half")
        out["r"][c] = {"team_seasons": int(len(share)), "r": float(share["first"].corr(share["second"]))}
    out["pass"] = bool(any(out["r"][c]["r"] >= GATE for c in ("TE", "RB") if c in out["r"]))
    return out


if __name__ == "__main__":
    out = gate()
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
