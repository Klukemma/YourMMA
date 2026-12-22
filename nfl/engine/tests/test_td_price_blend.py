"""B1-01: the TD price blend's rows, fit and gate (registered; scored in 2027)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import td_price_blend as tb  # noqa: E402


def _pick(gid, week, kickoff, players, season=2026):
    return gid, {"season": season, "week": week, "game_type": "REG", "kickoff": kickoff, "td_graded": True,
                 "td_all_graded": True, "home_td": players[:1], "away_td": [], "home_td_all": players,
                 "away_td_all": []}


def test_a_price_counts_only_inside_the_36_hours_before_kickoff():
    k = "2026-11-29T18:00:00Z"
    players = [
        {"gsis_id": "a", "prob": 0.3, "scored": True, "price": {"implied": 0.4, "as_of": "2026-11-28T09:00:00Z"}},
        {"gsis_id": "b", "prob": 0.2, "scored": False, "price": {"implied": 0.25, "as_of": "2026-11-27T05:00:00Z"}},
        {"gsis_id": "c", "prob": 0.1, "scored": False, "price": {"implied": 0.12, "as_of": "2026-11-29T18:30:00Z"}},
        {"gsis_id": "d", "prob": 0.1, "scored": False, "price": None},
    ]
    log = {"picks": dict([_pick("g1", 13, k, players), _pick("g2", 13, k, players, season=2027)])}
    r = tb.rows(log, 2026)
    assert r["price"].tolist()[0] == 0.4 and r["price"].isna().tolist() == [False, True, True, True]
    assert r["top3"].tolist() == [True, False, False, False] and len(tb.rows(log, 2027)) == 4


def test_the_fit_recovers_a_known_mix_and_the_gate_needs_both_bounds_below_zero():
    rng = np.random.default_rng(7)
    n = 6000
    ours, price = rng.uniform(0.05, 0.6, n), rng.uniform(0.05, 0.6, n)
    z = -0.2 + 0.4 * tb._logit(ours) + 0.7 * tb._logit(price)
    y = rng.random(n) < 1 / (1 + np.exp(-z))
    priced = pd.DataFrame({"game_id": [f"g{i // 20}" for i in range(n)], "ours": ours, "price": price, "scored": y})
    f = tb.fit(priced)
    assert np.allclose(f["mix"], [-0.2, 0.4, 0.7], atol=0.12)
    m, se = tb.clustered(np.full(10, -0.01) + np.arange(10) * 1e-4, list("aabbccddee"))
    assert m < 0 and se > 0


def test_the_plan_is_registered_and_states_its_power():
    stored = tb.check_plan()
    assert stored["sha256"] == tb.plan_sha256()
    assert "Smallest detectable effect" in tb.plan_text() and "underpowered" in tb.plan_text()
    assert tb.Z == 2.24 and tb.WINDOW_H == 36
