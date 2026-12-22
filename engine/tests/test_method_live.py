"""G1-17 / D1-13: each new UFC pick logs the method and finish chances the
app shows (and, beside them, the prop legs' estimates and the round chart),
and grading reports their live log loss with counts."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grade  # noqa: E402

PRED = {"red": "Ana Lima", "blue": "Bo Diaz", "winner": "Ana Lima", "win_prob": 0.6, "confidence": 0.2,
        "method": "KO/TKO", "method_probs": {"KO/TKO": 0.5, "Submission": 0.2, "Decision": 0.3}, "p_finish": 0.7}


def test_a_new_pick_carries_three_chances_that_sum_to_one_and_the_finish_chance():
    row = grade.pick_record(PRED, "UFC X", "2026-12-27")
    assert set(row["method_probs"]) == {"KO/TKO", "Submission", "Decision"}
    assert math.isclose(sum(row["method_probs"].values()), 1.0) and row["p_finish"] == 0.7
    assert grade.pick_record(dict(PRED, method_probs={}), "UFC X", "2026-12-27")["method_probs"] is None


def test_what_the_app_shows_is_kept_on_the_newest_pick_and_matches_it():
    old = dict(grade.pick_record(PRED, "UFC X", "2026-12-27"), timestamp="2026-12-26T10:00:00")
    new = dict(grade.pick_record(PRED, "UFC X", "2026-12-27"), timestamp="2026-12-27T10:00:00")
    history = {"predictions": [old, new]}
    shown = dict(PRED, method_legs=[{"type": "KO/TKO", "corner": "red", "chance": 0.3, "est_decimal": 3.1,
                                     "error_pct": 24.0, "source": "estimated", "fighter": "Ana Lima"}],
                 simulation={"finish_by_round": [0.3, 0.2, 0.1]})
    assert grade.attach_shown(history, "2026-12-27", [shown]) == 1
    assert "shown" not in old and new["shown"]["method_probs"] == new["method_probs"]
    assert new["shown"]["p_finish"] == new["p_finish"] and new["shown"]["finish_by_round"] == [0.3, 0.2, 0.1]
    assert new["shown"]["method_legs"][0]["est_decimal"] == 3.1 and "fighter" not in new["shown"]["method_legs"][0]


def test_live_method_and_finish_log_loss_with_counts():
    rows = [dict(grade.pick_record(PRED, "UFC X", "2026-12-27"), actual_method="KO/TKO"),
            dict(grade.pick_record(PRED, "UFC X", "2026-12-27"), actual_method="Decision"),
            dict(grade.pick_record(dict(PRED, method_probs=None, p_finish=None), "UFC X", "2026-12-27"),
                 actual_method="Submission"),
            dict(grade.pick_record(PRED, "UFC X", "2026-12-27"), actual_method=None)]
    out = grade.method_live(rows)
    assert out["graded_with_a_method"] == 3 and out["not_logged"] == 1
    assert out["method"] == {"n": 2, "log_loss": pytest.approx((-math.log(0.5) - math.log(0.3)) / 2)}
    assert out["finish"] == {"n": 2, "log_loss": pytest.approx((-math.log(0.7) - math.log(0.3)) / 2)}
    assert out["market"] is None and "2024" in out["market_reason"]
