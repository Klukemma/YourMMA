"""G1-16: shared/market_record.py, the one scorer the NFL and soccer apps
use to put the market's own record beside ours on the same games."""
import math
import sys
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import market_record as mr  # noqa: E402


def _row(ours, market, outcome, group, pick=None):
    o = {"home": ours, "away": 1 - ours}
    return {"ours": o, "ours_pick": pick or mr.likeliest(o), "outcome": outcome, "group": group,
            "market": None if market is None else {"home": market, "away": 1 - market}}


def test_the_market_is_scored_only_where_a_price_was_logged_and_ours_again_on_those():
    rows = [_row(0.7, 0.6, "home", "w1"), _row(0.4, None, "home", "w1"), _row(0.55, 0.45, "away", "w2"),
            _row(0.2, 0.3, "away", "w2"), _row(0.5, 0.5, "home", "w3")]
    out = mr.score(rows)
    assert out["all"] == {"games": 5, "right": 3, "rate": 0.6}
    assert out["priced"] == 4 and out["ours"]["games"] == out["market"]["games"] == 4
    priced = [r for r in rows if r["market"]]
    ours = [-math.log(r["ours"][r["outcome"]]) for r in priced]
    mkt = [-math.log(r["market"][r["outcome"]]) for r in priced]
    assert math.isclose(out["ours"]["log_loss"], sum(ours) / 4)
    assert math.isclose(out["market"]["log_loss"], sum(mkt) / 4)
    # A tie at 0.5 goes to the first outcome listed, the home side, for both:
    # ours miss the third game (0.55 home, away won), the market hits all four.
    assert out["ours"]["right"] == 3 and out["market"]["right"] == 4
    # The interval is grouped by week: the cluster-robust standard error.
    d = [a - b for a, b in zip(ours, mkt)]
    mean = sum(d) / 4
    sums = [d[0] - mean, d[1] + d[2] - 2 * mean, d[3] - mean]
    se = math.sqrt(3 / 2 * sum(x * x for x in sums)) / 4
    z = NormalDist().inv_cdf(0.5 + mr.LEVEL / 2)
    assert math.isclose(out["diff"]["mean"], mean)
    assert math.isclose(out["diff"]["lo"], mean - z * se) and math.isclose(out["diff"]["hi"], mean + z * se)
    assert out["diff"]["groups"] == 3 and out["small"] is True


def test_no_price_logged_leaves_the_market_out_and_a_large_record_is_not_small():
    none = mr.score([_row(0.7, None, "home", "w1")])
    assert none["priced"] == 0 and none["market"] is None and none["diff"] is None and none["small"] is None
    many = mr.score([_row(0.6, 0.62, "home" if i % 3 else "away", f"w{i % 12}") for i in range(120)])
    assert many["small"] is False and many["diff"]["groups"] == 12
