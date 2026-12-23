"""The upsets filter's past record: the registered test's selection and
measures (engine/experiments/upset_record_test.py) and the line each app's
exporter carries (shared/upset_record.py)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "engine", ROOT / "shared"):
    sys.path.insert(0, str(p))
import upset_record as ur  # noqa: E402

# The test module puts the NFL and soccer engines on the path (G1-20's
# loaders); the rest of this suite does not see them.
_held = list(sys.path)
from experiments import upset_record_test as t  # noqa: E402
sys.path[:] = _held


def _games(**cols):
    n = len(next(iter(cols.values())))
    base = {"cluster": [f"w{i}" for i in range(n)], "season": [2020] * n}
    return pd.DataFrame({**base, **cols})


def test_a_side_passes_only_at_the_price_floor_and_the_chance_floor_and_the_draw_never():
    f = _games(c_h=[0.30, 0.29, 0.45, 0.31, np.nan], c_a=[0.50, 0.40, 0.30, 0.31, 0.4],
               d_h=[2.50, 3.00, 2.49, 2.60, 3.0], d_a=[1.60, 2.40, 2.80, 2.70, 3.0],
               m_h=[0.38, 0.32, 0.39, 0.36, 0.3], m_a=[0.62, 0.40, 0.34, 0.35, 0.3],
               w_h=[True, False, False, False, True], w_a=[False, False, True, True, False])
    s = t.sides(f, ["c_h", "c_a"], ["d_h", "d_a"], ["m_h", "m_a"], ["w_h", "w_a"])
    # home of game 0 (2.50 and 0.30 exactly), away of game 2, both sides of game 3; game 4's home has no chance
    assert sorted(zip(s["cluster"], s["side"])) == [("w0", "c_h"), ("w2", "c_a"), ("w3", "c_a"), ("w3", "c_h"),
                                                    ("w4", "c_a")]
    assert s.loc[s["cluster"] == "w0", "won"].tolist() == [True]
    # the dry run never sees an outcome
    assert "won" not in t.sides(f, ["c_h", "c_a"], ["d_h", "d_a"], ["m_h", "m_a"]).columns


def test_american_prices_become_decimal_and_plus_150_is_the_floor():
    d = t.decimal_from_american([150, -200, 100, 50, np.nan, 149])
    assert d[0] == 2.5 and d[1] == 1.5 and d[2] == 2.0 and math.isnan(d[3]) and math.isnan(d[4])
    assert d[5] < t.MIN_DECIMAL <= d[0]


def _picks(won, decimal, chance, market, clusters=None):
    n = len(won)
    return pd.DataFrame({"cluster": clusters or [f"c{i}" for i in range(n)], "season": [2020] * n,
                         "side": "c_h", "chance": chance, "decimal": decimal, "market": market, "won": won})


def test_the_flat_return_and_the_gaps_are_the_plain_sums():
    p = _picks([True, False, False, True], [3.0, 2.5, 2.8, 2.6], [0.35, 0.3, 0.32, 0.4], [0.33, 0.38, 0.34, 0.37])
    r = t.record(p, seed=1)
    assert r["picks"] == 4 and r["won"] == 2
    assert r["roi"] == pytest.approx((3.0 + 2.6 - 4) / 4)
    assert r["gap_chance"] == pytest.approx(0.5 - np.mean([0.35, 0.3, 0.32, 0.4]))
    assert r["gap_market"] == pytest.approx(0.5 - np.mean([0.33, 0.38, 0.34, 0.37]))
    assert r["roi_lo"] <= r["roi"] <= r["roi_hi"] and r["reason"] == "too few past picks to measure a return"
    assert t.record(p.iloc[:0], seed=1)["reason"] == "no past pick passed the filter"


def test_the_bootstrap_resamples_whole_clusters_and_repeats_with_its_seed():
    rng = np.random.default_rng(0)
    n = 600
    clusters = [f"d{i // 6}" for i in range(n)]
    v = rng.normal(0, 1, n)
    a = t.cluster_bootstrap(clusters, {"x": v}, draws=2000, seed=7)
    assert a == t.cluster_bootstrap(clusters, {"x": v}, draws=2000, seed=7)
    lo, hi = a["x"]
    assert lo < v.mean() < hi
    # one value per cluster, repeated: the clusters are the units, so the interval
    # is as wide as 100 draws', not 600's
    per = np.repeat(rng.normal(0, 1, 100), 6)
    lo2, hi2 = t.cluster_bootstrap(clusters, {"x": per}, draws=2000, seed=7)["x"]
    se = per.reshape(100, 6)[:, 0].std() / math.sqrt(100)
    assert (hi2 - lo2) == pytest.approx(2 * 1.96 * se, rel=0.15)


def test_the_dry_run_measures_precision_from_the_market_alone():
    p = _picks([True] * 3, [2.5, 3.0, 4.0], [0.3, 0.35, 0.3], [0.38, 0.31, 0.24]).drop(columns="won")
    out = t.precision(p)
    m, d = np.array([0.38, 0.31, 0.24]), np.array([2.5, 3.0, 4.0])
    assert out["roi_se"] == pytest.approx(math.sqrt((m * (1 - m) * d * d).sum()) / 3)
    assert out["roi_mde"] == pytest.approx((1.959964 + 0.841621) * out["roi_se"])
    assert out["implied_roi_market"] == pytest.approx((m * d - 1).mean())


def test_the_plan_states_its_definition_and_what_it_can_detect():
    doc = t.__doc__
    plan = doc[doc.index("PRE-REGISTERED PLAN"):doc.index("POST-REGISTRATION NOTES")]
    assert "Smallest detectable effect" in plan and "THE CLOSING PRICE" in plan
    assert "decimal 2.5 or more" in plan and "0.3 or more" in plan and "never the draw" in plan
    assert (t.MIN_DECIMAL, t.MIN_CHANCE) == (2.5, 0.3)
    assert "The market is hard to beat." in plan


# ------------------------------------------------------------------ the line

def _result(tmp_path, **by_sport):
    f = tmp_path / "upset_record_test.json"
    f.write_text(json.dumps({"body": {"definition": {"min_decimal": 2.5, "min_chance": 0.3},
                                      "by_sport": by_sport}}))
    return f


def _block(**kw):
    b = {"picks": 774, "won": 270, "mean_chance": 0.3527, "market_chance": 0.3482, "roi": -0.021,
         "roi_lo": -0.11, "roi_hi": 0.07, "scope": "NFL seasons 2016-2025, at the closing moneyline",
         "seasons": "2016-2025"}
    b.update(kw)
    return b


def test_the_line_has_the_shape_the_apps_read_and_its_sentence_is_built_from_its_numbers(tmp_path):
    f = _result(tmp_path, NFL=_block())
    r = ur.record("NFL", f)
    assert list(r) == list(ur.KEYS)
    assert r["min_decimal"] == 2.5 and r["min_chance"] == 0.3 and r["picks"] == 774 and r["won"] == 270
    assert r["sentence"] == ("In 2016-2025, 774 NFL underdogs at +150 or longer that our chances gave 30% or more "
                             "won 270 (34.9%); we gave them 35.3% on average and the market 34.8%. One unit on each "
                             "at the closing price returned -2.1% (95% interval -11.0% to +7.0%): no profit or loss "
                             "shown beyond chance. The market is hard to beat.")
    soccer = ur.record("soccer", _result(tmp_path, soccer=_block(seasons="2019-2025")))
    assert "home or away underdogs at 2.50 or more" in soccer["sentence"]


@pytest.mark.parametrize("lo,hi,word", [(-0.2, -0.01, "a loss beyond chance"),
                                        (-0.05, 0.04, "no profit or loss shown beyond chance"),
                                        (0.01, 0.2, "a profit beyond chance over those seasons")])
def test_the_return_is_worded_by_its_interval_alone(tmp_path, lo, hi, word):
    s = ur.record("UFC", _result(tmp_path, UFC=_block(roi_lo=lo, roi_hi=hi)))["sentence"]
    assert word in s and s.endswith(ur.MARKET) and "closing price" in s


def test_a_missing_number_comes_with_its_reason(tmp_path):
    gone = ur.record("NFL", tmp_path / "none.json")
    assert gone["reason"] == ur.NOT_RUN and all(gone[k] is None for k in ur.KEYS)
    few = ur.record("NFL", _result(tmp_path, NFL=_block(picks=12, won=4,
                                                         reason="too few past picks to measure a return")))
    assert few["picks"] == 12 and few["roi"] is None and few["sentence"] is None
    assert few["reason"] == "too few past picks to measure a return"


def test_the_mma_export_carries_the_ufc_line():
    import app_export as ax
    assert ax.upset_record() == ur.record("UFC")


def test_the_result_on_file_is_what_each_line_reads():
    """Once run, every sport's line carries a return or its reason, from
    the committed result."""
    if not ur.RESULT.exists():
        pytest.skip("the registered test has not run")
    for sport in ur.SPORTS:
        r = ur.record(sport)
        assert r["picks"] is not None and (r["roi"] is not None or r.get("reason"))
        if r["roi"] is not None:
            assert r["roi_lo"] <= r["roi"] <= r["roi_hi"] and r["sentence"].endswith(ur.MARKET)
