"""A draft-capital starting point (DRAFT) for the touchdown model. Shipped
by experiments/draft_prior_test.py (B1-16; pre-registered, run once on
2026-12-23: log loss -0.00099 over every row of 2014-2026, better in
2014-2019, 2020-2025 and 2026 alike; -0.032 on players' first games).
This module computes exactly that test's columns;
tests/test_nfl_shipped_features.py requires the same values on every row.

From the draft record (nfl_data.load_draft: nflverse players.csv's
draft_year, draft_pick - the overall pick - and rookie_season, fixed on
draft day), for a row of season S with g = nfl_td's `games` column (which
is log(1 + his NFL games before the game)) and fade = 1 / (1 + log(1 + g)):
  dp_pick   log(overall pick) x fade; undrafted, or no record: log(260)
  dp_years  min(S - entry, 10) x fade, with entry his draft year, else his
            rookie season, else S
  dp_fade   fade
fade is 1 at a debut, 0.59 after one game, 0.48 after ten, 0.40 after a
hundred. years_of_experience (read as of the download) is never used.
"""

import numpy as np
import pandas as pd

DRAFT = ["dp_pick", "dp_years", "dp_fade"]
UNDRAFTED = 260
MAX_YEARS = 10


def add_draft(frame, draft, season=None):
    """`frame` (gsis_id, games, and season unless `season` is given) with
    DRAFT."""
    f = frame.copy()
    d = draft.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id")
    pick = pd.to_numeric(f["gsis_id"].map(d["draft_pick"]), errors="coerce")
    pick = pick.where(pick > 0, UNDRAFTED).fillna(UNDRAFTED).clip(upper=UNDRAFTED)
    entry = pd.to_numeric(f["gsis_id"].map(d["draft_year"]), errors="coerce")
    entry = entry.fillna(pd.to_numeric(f["gsis_id"].map(d["rookie_season"]), errors="coerce"))
    s = f["season"].astype(float) if season is None else pd.Series(float(season), index=f.index)
    years = (s - entry.fillna(s)).clip(lower=0, upper=MAX_YEARS)
    fade = 1.0 / (1.0 + np.log1p(f["games"].astype(float).clip(lower=0)))
    f["dp_pick"] = np.log(pick.astype(float)) * fade
    f["dp_years"] = years * fade
    f["dp_fade"] = fade
    return f
