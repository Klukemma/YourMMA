"""D1-11 and D1-15's fixed rules: the ranked probability score, the round
outcome, and the stat-robbed round rule."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from experiments import round_chart_test as rc  # noqa: E402
from experiments import stat_robbed_test as sr  # noqa: E402


def test_rps_is_zero_for_a_sure_right_chart_and_worst_for_the_far_end():
    assert rc.rps([0, 0, 0, 1], 3) == 0
    assert rc.rps([1, 0, 0, 0], 3) == pytest.approx(1.0)
    near = rc.rps([0, 0, 1, 0], 3)
    far = rc.rps([1, 0, 0, 0], 3)
    assert near < far


def test_outcome_index():
    assert rc.outcome_index("Decision", 3, 3) == 3
    assert rc.outcome_index("KO/TKO", 1, 5) == 0
    assert rc.outcome_index("Submission", 4, 3) is None


def test_pooled_chart_and_split_fallback():
    assert np.allclose(rc.pooled_chart([0, 0, 3, 3], 3), [0.5, 0, 0, 0.5])
    split = rc.split_model([0.1] * 5, [0, 1, 2, 0, 1], 3)
    assert np.allclose(split([0.2, 0.3]).sum(axis=1), 1)


def _round(rkd, bkd, rs, bs, rc_, bc_):
    return {"r_kd": rkd, "b_kd": bkd, "r_sig_landed": rs, "b_sig_landed": bs, "r_ctrl": rc_, "b_ctrl": bc_}


@pytest.mark.parametrize("row,want", [
    (_round(1, 0, 10, 40, "0:00", "3:00"), 1),      # a knockdown outranks strikes
    (_round(0, 0, 30, 20, "0:00", "3:00"), 1),      # then strikes
    (_round(0, 0, 20, 20, "1:00", "0:30"), 1),      # then control
    (_round(0, 0, 20, 20, "1:00", "1:00"), 0),      # all even: nobody
    (_round(0, 0, 20, 25, "1:00", "0:00"), -1),
    (_round(0, 0, 20, 20, None, "1:00"), 0),        # a missing field: nobody
])
def test_the_round_rule(row, want):
    assert sr.round_winner(row) == want


def test_robbed_and_lucky_flag_the_next_bout():
    archive = pd.DataFrame([
        ("f1", pd.Timestamp("2020-01-01"), "Ann", "Bea", "Bea", "Decision - Split"),
        ("f2", pd.Timestamp("2020-06-01"), "Ann", "Cid", "Cid", "KO/TKO"),
        ("f3", pd.Timestamp("2020-07-01"), "Bea", "Dee", "Bea", "Decision - Unanimous"),
    ], columns=["fight_id", "date", "r_name", "b_name", "winner", "method"])
    flagged = sr.flags(archive, {"f1": 2, "f3": 1})
    assert sorted((n, f) for n, _, f in flagged) == [("Ann", 1), ("Bea", -1)]
    nxt = sr.next_bouts(archive, flagged)
    from name_resolution import norm_name
    assert nxt == {(norm_name("Ann"), pd.Timestamp("2020-06-01").date()): 1,
                   (norm_name("Bea"), pd.Timestamp("2020-07-01").date()): -1}


def test_the_stat_robbed_run_never_writes_the_odds_files():
    src = Path(sr.__file__).read_text()
    body = src[src.index("def harness_rows():"):src.index("from experiments import residual_harness as rh")]
    assert "odds_cache.flush_settled = " in body and "odds_cache.save = " in body
    assert "PREDICTIONS_LOG" in body and "APP_DATA_DIR" in body
