"""experiments/band_test.py (B1-12): the plan is the registered one, and
the range is as the plan writes it, on hand-made numbers (no real outcome
is read here)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import band_test as bt_  # noqa: E402
import props_design as pdz  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not bt_.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(bt_.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(bt_.__doc__)


def test_the_plan_states_its_rule_and_power():
    plan = pdz.plan_text(bt_.__doc__)
    for words in ("50% +- 3 points", "at least 300 rows", "Smallest detectable effect", "est.",
                  "no chance of going over a line is computed or shown"):
        assert words in plan
    assert "@@" not in plan


def test_the_range_holds_half_of_a_known_spread_and_falls_back_on_thin_cells():
    rng = np.random.default_rng(1)
    p = rng.uniform(20, 70, 40000)
    y = (np.sqrt(p) + rng.normal(0, 1.5, p.size)).clip(0) ** 2
    pos = np.where(rng.random(p.size) < 0.995, "WR", "TE")       # TE: under 100 rows per bin
    band = bt_.Band().fit(p, y, pos, "rec")
    lo, hi = band.range(p, pos)
    assert ((y >= lo) & (y <= hi)).mean() == pytest.approx(0.5, abs=0.01)
    assert np.all(lo <= p) and np.all(p <= hi)
    assert ("TE", 3) not in band.by_cell and 3 in band.by_bin
    q = band.quartiles(np.array([25.0]), np.array(["TE"]))
    assert tuple(q[0]) == band.by_bin[3]
