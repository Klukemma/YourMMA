"""experiments/draft_prior_test.py (B1-16): the plan is the registered one,
and the draft columns are as the plan writes them, on hand-made rows (no
real outcome is read here)."""

import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import draft_prior_test as dp  # noqa: E402
import props_design as pdz  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    if not dp.PLAN_FILE.exists():
        pytest.skip("not registered yet")
    assert json.loads(dp.PLAN_FILE.read_text())["sha256"] == pdz.plan_sha256(dp.__doc__)


def test_the_plan_states_its_rule_and_power():
    plan = pdz.plan_text(dp.__doc__)
    for words in ("z = 1.9600", "family of one", "2014-2019, 2020-2025 and 2026 alone",
                  "Smallest detectable effect", "is NOT used", "stays blank"):
        assert words in plan
    assert "@@" not in plan


def test_the_draft_reads_in_full_at_a_debut_and_fades_with_games():
    draft = pd.DataFrame({"gsis_id": ["first", "udfa", "late"], "draft_year": [2020, None, 2015],
                          "draft_pick": [5, None, 250], "rookie_season": [2020, 2019, 2015]})
    f = pd.DataFrame({"gsis_id": ["first", "udfa", "late", "nobody"], "season": [2020, 2021, 2030, 2022],
                      "games": [0, 0, 20, 3]})
    out = dp.add_draft(f, draft).set_index("gsis_id")
    assert out.loc["first", "dp_fade"] == 1 and out.loc["first", "dp_pick"] == pytest.approx(math.log(5))
    assert out.loc["first", "dp_years"] == 0
    assert out.loc["udfa", "dp_pick"] == pytest.approx(math.log(260)) and out.loc["udfa", "dp_years"] == 2
    fade = 1 / (1 + math.log(21))
    assert out.loc["late", "dp_fade"] == pytest.approx(fade)
    assert out.loc["late", "dp_years"] == pytest.approx(10 * fade)            # capped at 10
    assert out.loc["nobody", "dp_years"] == 0
    assert out.loc["nobody", "dp_pick"] == pytest.approx(math.log(260) / (1 + math.log(4)))
