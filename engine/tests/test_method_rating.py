"""D1-14: the method-weighted rating replay (engine/method_rating.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import method_rating as mr  # noqa: E402
import ratings  # noqa: E402

BOUTS = pd.DataFrame([
    ("2020-01-01", "A", "B", "A", "KO/TKO", 1),
    ("2020-02-01", "C", "A", "A", "Decision - Split", 3),
    ("2020-03-01", "B", "C", "C", "Decision - Unanimous", 3),
    ("2020-04-01", "A", "D", "D", "Submission", 2),
    ("2020-05-01", "B", "D", None, "Overturned", 2),
    ("2020-06-01", "C", "D", "C", "Decision - Majority", 3),
], columns=["date", "r_name", "b_name", "winner", "method", "finish_round"])


def test_every_weight_one_is_the_shipped_replay():
    ref, _ = ratings.replay(BOUTS[["date", "r_name", "b_name", "winner"]])
    got = mr.replay(BOUTS)
    for c in ("r_mu_pre", "r_sigma_pre", "b_mu_pre", "b_sigma_pre"):
        assert np.allclose(got[c], ref[c], atol=1e-12)


@pytest.mark.parametrize("method,rnd,kind", [
    ("KO/TKO", 1, "r1"), ("SUB Rear Naked Choke", 2, "later"), ("TKO - Doctor's Stoppage", 1, "r1"),
    ("Decision - Split", 3, "split"), ("S-DEC", 3, "split"), ("Decision - Majority", 3, "majority"),
    ("U-DEC", 3, "unanimous"), ("DQ", 2, "unanimous"), ("Could Not Continue", 2, "later")])
def test_each_result_has_its_kind(method, rnd, kind):
    assert mr.kind_of(method, rnd) == kind


def test_the_weights_are_in_order_by_construction():
    w = mr.weights_from_steps([0.0, 0.2, -1.0, 0.1, 0.3])
    order = [w[k] for k in ("split", "majority", "unanimous", "later", "r1")]
    assert order == sorted(order) and w["split"] == 0.0


def test_a_split_decision_at_weight_zero_moves_nothing():
    w = dict(mr.weights_from_steps([0, 1, 0, 0, 0]))
    pre = mr.replay(BOUTS, w)
    # C v A (split) moved neither: A's rating before bout 4 is what it was after bout 1.
    after_one = mr.replay(BOUTS.iloc[:2], w).iloc[1]
    assert pre.iloc[3]["r_mu_pre"] == pytest.approx(after_one["b_mu_pre"])


def test_nothing_after_the_fit_window_is_read(monkeypatch):
    late = BOUTS.assign(date=["2016-01-01", "2016-02-01", "2016-03-01", "2019-01-01", "2019-02-01", "2019-03-01"])
    seen = []
    real = mr.replay
    monkeypatch.setattr(mr, "replay", lambda df, *a, **k: seen.append(df["date"].max()) or real(df, *a, **k))
    mr.fit_steps(late, years=(2016, 2017))
    assert seen and max(seen) < "2018"
