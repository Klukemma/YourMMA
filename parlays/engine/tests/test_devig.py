"""C1-18: the shared margin removal (devig.py) and its pre-registered test
(experiments/devig_test.py)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "experiments"))

import devig as dv  # noqa: E402
import devig_test as dt  # noqa: E402

BOOKS = ([1.5, 2.8], [1.4, 4.5, 8.0], [2.1, 3.3, 3.6], [1.91, 1.91], [3.5, 9.0, 2.6, 7.0, 13.0, 4.33])


@pytest.mark.parametrize("method", dv.METHODS)
@pytest.mark.parametrize("prices", BOOKS)
def test_every_method_gives_chances_that_add_to_one_in_price_order(method, prices):
    p = dv.devig(prices, method)
    assert math.isclose(sum(p), 1.0, abs_tol=1e-9)
    assert all(0 < x < 1 for x in p)
    order = sorted(range(len(prices)), key=lambda i: prices[i])
    assert [p[i] for i in order] == sorted(p, reverse=True)


def test_proportional_is_the_share_of_the_book_these_files_use():
    p = dv.devig([1.5, 2.8], "proportional")
    book = 1 / 1.5 + 1 / 2.8
    assert math.isclose(p[0], (1 / 1.5) / book)


def test_the_other_methods_take_more_of_the_margin_from_the_longshot():
    prop = dv.devig([1.4, 4.5, 8.0], "proportional")
    for m in ("additive", "power", "shin"):
        assert dv.devig([1.4, 4.5, 8.0], m)[2] < prop[2]
        assert dv.devig([1.4, 4.5, 8.0], m)[0] > prop[0]


def test_for_two_outcomes_shin_is_the_equal_margin():
    for prices in ([1.5, 2.8], [1.25, 4.2], [1.91, 1.95]):
        assert np.allclose(dv.devig(prices, "shin"), dv.devig(prices, "additive"), atol=1e-9)


def test_a_book_with_no_margin_is_left_as_it_is():
    fair = [2.0, 4.0, 4.0]
    for m in dv.METHODS:
        assert np.allclose(dv.devig(fair, m), [0.5, 0.25, 0.25], atol=1e-9)


def test_the_additive_floor_keeps_a_long_price_above_zero_and_is_counted():
    p = dv.devig([1.05, 15.0, 30.0], "additive")
    assert min(p) >= dv.ADDITIVE_FLOOR * 0.99
    assert dv.additive_floored([[1 / 1.01, 1 / 26.0, 1 / 101.0], [1 / 1.9, 1 / 1.9, np.nan]]) == 1
    assert min(dv.devig([1.01, 26.0, 101.0], "additive")) >= dv.ADDITIVE_FLOOR * 0.99


def test_a_bad_price_set_is_refused():
    with pytest.raises(ValueError):
        dv.devig([1.0, 3.0])
    with pytest.raises(ValueError):
        dv.devig([2.0])
    with pytest.raises(ValueError):
        dv.devig([1.5, 2.5], "logit")


def test_a_leg_rows_two_way_set_is_rebuilt_from_its_price_and_no_vig_chance():
    d, q = 1.6667, 0.586093
    pick, other = dv.two_way_from_pick(d, q)
    assert pick == d
    assert math.isclose((1 / pick) / (1 / pick + 1 / other), q, rel_tol=1e-9)
    assert dv.two_way_from_pick(1.5, 1.0) is None


def test_the_plan_states_its_power_and_its_rule_and_is_registered():
    text = " ".join(dt.plan_text().split())
    assert "Smallest detectable effect" in text
    assert "REPLACES proportional in the report column only if" in text
    assert "never changes a v1 or v2 ticket" in text
    stored = json.loads(dt.PLAN_FILE.read_text())
    assert stored["sha256"] == dt.plan_sha256()
    assert set(stored["inputs"]) == {"events"}


def test_the_dry_run_reads_no_outcome():
    src = Path(dt.__file__).read_text()
    assert 'usecols=cols)   # --dry-run never reads "outcome"' in src
    assert "load_events(prices_only=True)" in src.split("def dry_run")[1].split("def losses")[0]


def test_the_day_clustered_se_of_a_constant_difference_is_zero():
    import pandas as pd
    ev = pd.DataFrame({"family": ["a", "a", "b", "b"], "day": ["d1", "d2", "d1", "d2"]})
    w = np.array([0.25, 0.25, 0.25, 0.25])
    mean, se = dt.clustered([0.1, 0.1, 0.1, 0.1], w, ev)
    assert math.isclose(mean, 0.1) and se == 0.0


def test_the_run_is_the_registered_plans_and_its_verdict_is_read_from_it():
    """Run once: the result carries the plan it ran under; the README's
    sentence follows the verdict on file."""
    r = json.loads(dt.OUT.read_text())
    assert r["plan_sha256"] == json.loads(dt.PLAN_FILE.read_text())["sha256"]
    lows = {r["periods"][p]["lowest"] for p in dt.PERIODS}
    assert (r["verdict"]["method"] != "proportional") == (len(lows) == 1 and lows != {"proportional"} and all(
        r["periods"][p]["vs_proportional"][next(iter(lows))]["below_zero"] for p in dt.PERIODS))
    readme = (ENGINE.parent / "README.md").read_text()
    if r["verdict"]["method"] == "proportional":
        assert "the proportional reading stays and no other column is shown" in readme
