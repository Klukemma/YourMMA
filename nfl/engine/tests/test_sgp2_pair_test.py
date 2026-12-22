"""experiments/sgp2_pair_test.py: (0.725, 0.275) against (0.65, 0.45),
pre-registered. These check the plan is the registered one and the
decision is the objective as written, on hand-made cells and tickets (no
real hit rate is computed here)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import sgp2_pair_test as pt  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    assert json.loads(pt.PLAN_FILE.read_text())["sha256"] == pt.plan_sha256()


def test_the_plan_names_the_pairs_the_measure_and_what_it_does_not_credit():
    plan = pt.plan_text()
    for words in ("CHALLENGER = (0.725, 0.275), INCUMBENT = (0.65, 0.45)", "at least 25% of the pooled games",
                  "What the measure does not credit", "Nothing of the challenger has been computed",
                  "otherwise the INCUMBENT stays", "numpy seed 20261222"):
        assert words in plan
    assert pt.CHALLENGER == (0.725, 0.275) and pt.INCUMBENT == (0.65, 0.45)


def _cell(games, tickets, won, lost):
    return {"games": games, "small": {"tickets": tickets, "won": won, "lost": lost}}


def test_the_higher_hit_rate_wins_among_eligible_pairs():
    pooled = {pt.INCUMBENT: _cell(100, 30, 13, 17), pt.CHALLENGER: _cell(100, 30, 14, 16)}
    assert pt.decide(pooled) == (pt.CHALLENGER, None)
    pooled = {pt.INCUMBENT: _cell(100, 30, 14, 16), pt.CHALLENGER: _cell(100, 30, 13, 17)}
    assert pt.decide(pooled) == (pt.INCUMBENT, None)


def test_coverage_under_the_floor_is_not_eligible_and_neither_keeps_the_incumbent():
    pooled = {pt.INCUMBENT: _cell(100, 30, 10, 20), pt.CHALLENGER: _cell(100, 24, 20, 4)}
    assert pt.decide(pooled) == (pt.INCUMBENT, None)
    pooled = {pt.INCUMBENT: _cell(100, 20, 10, 10), pt.CHALLENGER: _cell(100, 24, 20, 4)}
    winner, why = pt.decide(pooled)
    assert winner == pt.INCUMBENT and why


def test_a_tie_goes_to_coverage_then_the_lower_confident():
    pooled = {pt.INCUMBENT: _cell(100, 30, 15, 15), pt.CHALLENGER: _cell(100, 40, 20, 20)}
    assert pt.decide(pooled)[0] == pt.CHALLENGER
    pooled = {pt.INCUMBENT: _cell(100, 40, 20, 20), pt.CHALLENGER: _cell(100, 40, 20, 20)}
    assert pt.decide(pooled)[0] == pt.INCUMBENT        # 0.65 < 0.725


def test_small_by_game_and_the_bootstrap_interval():
    recs = [{"game_id": g} for g in ("a", "b", "c")]
    built = [{"game_id": "a", "kind": "small", "built": True, "result": "won"},
             {"game_id": "b", "kind": "small", "built": True, "result": "lost"},
             {"game_id": "b", "kind": "medium", "built": True, "result": "won"},
             {"game_id": "c", "kind": "small", "built": False, "result": None}]
    assert pt.small_by_game(built, recs) == [1, 0, None]
    same = pt.boot_diff([1, 0, 1, 0] * 10, [1, 0, 1, 0] * 10, n=200)
    assert same["lo"] == same["hi"] == 0.0
