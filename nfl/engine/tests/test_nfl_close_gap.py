"""F1-02's check: the logged market price's gap to the closing price."""
import pandas as pd
import pytest

import nfl_export as nx
import nfl_odds as no


def test_the_gap_is_the_median_distance_to_the_no_vig_close_before_and_after_the_final_refresh():
    games = pd.DataFrame({"game_id": ["a", "b", "c", "d"], "home_ml": [-150, 120, -110, None],
                          "away_ml": [130, -140, -110, -110]})
    close_a, close_b = no._no_vig(-150, 130), no._no_vig(120, -140)
    graded = [
        {"game_id": "a", "kickoff": "2026-12-20T18:00:00Z", "market_prob": close_a + 0.01, "first": {"market_prob": close_a - 0.03}},
        {"game_id": "b", "kickoff": "2026-12-27T18:00:00Z", "market_prob": close_b - 0.002, "first": {"reason": "x"}},
        {"game_id": "c", "kickoff": "2026-12-27T18:00:00Z", "market_prob": None},
        {"game_id": "d", "kickoff": "2026-12-27T18:00:00Z", "market_prob": 0.5},        # no close on file
    ]
    out = nx.close_gap(graded, games)
    assert out["before"]["games"] == 1 and out["before"]["final"] == pytest.approx(0.01)
    assert out["before"]["first"] == pytest.approx(0.03)
    assert out["after"]["games"] == 1 and out["after"]["final"] == pytest.approx(0.002)
    assert out["after"]["first_games"] == 0 and out["after"]["first"] is None
    assert nx.close_gap(graded, None) == {"reason": "no schedule on file"}
