"""A1-19: one copy of the interval helpers, the pick-vs-market line read by
code ("a tie" when the interval holds zero), and each band's hit-rate
interval."""
import numpy as np
import pandas as pd
import pytest

import nfl_backtest as bt
from experiments import vacated_usage_test as vu
from experiments import wind_totals_test as wt


def test_the_experiments_use_the_shared_helpers_unchanged():
    rng = np.random.default_rng(3)
    d, g = rng.normal(size=60), np.repeat(np.arange(12), 5)
    assert vu.paired(d, g) == bt.paired_diff(d, g)
    # The Wilson formula the wind test ran with, worked by hand.
    z, w, n = 1.6449, 31, 50
    p = w / n
    lo = (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    assert wt.wilson_lower(w, n, z) == pytest.approx(lo) == bt.wilson(w, n, z)[0]
    assert bt.wilson(0, 0) == (None, None)


@pytest.mark.parametrize("lo,hi,word", [(-0.01, 0.002, "a tie"), (-0.01, -0.001, "the pick was closer"),
                                        (0.001, 0.01, "the market was closer"), (None, 0.1, None)])
def test_the_word_is_chosen_from_the_interval(lo, hi, word):
    assert bt.tie_word(lo, hi) == word


def _frame(n=320, seed=1):
    rng = np.random.default_rng(seed)
    home_ml = rng.choice([-250, -150, 120, 180], n)
    away_ml = np.where(home_ml < 0, 200, -140)
    return pd.DataFrame({"season": np.repeat([2016, 2017], n // 2), "week": np.tile(np.repeat(np.arange(1, 17), 10), 2),
                         "result": rng.choice([-7, 3, 10], n), "home_ml": home_ml, "away_ml": away_ml,
                         "spread_line": 0.0, "total_line": 44.0, "played": True})


def test_the_winner_report_carries_the_pick_against_the_market():
    f = _frame()
    p = bt.market_prob(f)
    r = bt.winner_report(f, p, "blend", periods=((2016, 2017),))["blend"]["2016-2017"]
    v = r["vs_market"]
    assert v["diff"] == pytest.approx(0) and v["word"] == "a tie"
    assert r["same_side_as_market"] == 1.0 and v["weeks"] == 32 and v["games"] == r["games"]


def test_each_band_has_its_hit_rate_interval():
    f = _frame()
    p = bt.market_prob(f)
    for row in bt.tier_report(f, p, periods=((2016, 2017),))["2016-2017"].values():
        if row["picks"]:
            assert row["lo"] <= row["hit_rate"] <= row["hi"] and row["level"] == bt.LEVEL
        else:
            assert row["lo"] is None and row["hi"] is None
