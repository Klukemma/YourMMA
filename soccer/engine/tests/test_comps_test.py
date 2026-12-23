"""experiments/comps_test.py: its plan, its rule and its arithmetic - on
made-up rows only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import comps_test as ct  # noqa: E402


def test_the_plan_states_what_it_can_detect_and_its_periods():
    text = ct.plan_text()
    assert "Smallest detectable effect" in text and "DEV 2009-2016, CONFIRM 2017-2025" in text
    assert ct.CUP_PERIODS["UECL"] == {"dev": (2021, 2022), "confirm": (2023, 2025), "warm": None}
    assert len(ct.CANDIDATES) == 8 and ct.CUTOFF == "2026-07-01"


def test_a_changed_plan_or_input_refuses_to_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "input_hashes", lambda: {"matches": "a", "espn_history": "b", "club_map": "c"})
    path = tmp_path / "plan.sha256"
    with pytest.raises(SystemExit):
        ct.check_plan(path)                                   # not registered
    ct.check_plan(path, register=True)
    assert ct.check_plan(path)["sha256"] == ct.plan_sha256()
    monkeypatch.setattr(ct, "input_hashes", lambda: {"matches": "a2", "espn_history": "b", "club_map": "c"})
    with pytest.raises(SystemExit, match="moved"):
        ct.check_plan(path)
    stored = json.loads(path.read_text())
    path.write_text(json.dumps(dict(stored, sha256="0" * 64)))
    with pytest.raises(SystemExit, match="changed"):
        ct.check_plan(path)


def test_the_rule_needs_both_baselines_beaten_in_both_periods():
    good = {"matches": 10, "model": 1.0, "base": 1.05, "home": 1.02}
    assert ct.verdict({"dev": good, "confirm": good})["pass"]
    assert not ct.verdict({"dev": good, "confirm": dict(good, home=0.99)})["pass"]
    assert not ct.verdict({"dev": dict(good, base=0.98), "confirm": good})["pass"]
    assert not ct.verdict({"dev": good, "confirm": {"matches": 0}})["pass"]


def test_the_predicted_error_shrinks_with_more_match_days_and_is_zero_for_identical_forecasts():
    rng = np.random.default_rng(1)
    def rows(n, days):
        p = rng.dirichlet([4, 3, 3], n)
        return pd.DataFrame({"m_h": p[:, 0], "m_d": p[:, 1], "m_a": p[:, 2], "b_h": 0.45, "b_d": 0.27, "b_a": 0.28,
                             "day": rng.integers(0, days, n)})
    small, big = ct.predicted_se(rows(200, 20)), ct.predicted_se(rows(2000, 200))
    assert 0 < big < small
    t = rows(100, 10)
    t[["b_h", "b_d", "b_a"]] = t[["m_h", "m_d", "m_a"]].to_numpy()
    assert ct.predicted_se(t) == pytest.approx(0, abs=1e-12)


def test_the_clustered_interval_uses_match_days():
    d = np.array([0.1, 0.1, -0.1, -0.1])
    out = ct.clustered(d, [1, 1, 2, 2])
    assert out["mean"] == 0 and out["days"] == 2 and out["se"] > 0
