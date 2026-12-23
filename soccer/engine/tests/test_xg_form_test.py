"""E1-19's registered test, on made-up rows: the plan is hashed and the
code refuses to look early or twice; the warm-up counts earlier days only;
the coverage rule and the verdict follow the plan. No forecast with
expected goals is computed here."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments import xg_form_test as xt
from experiments import shots_ratings as sr


def test_the_plan_is_registered_and_states_its_smallest_detectable_effect():
    stored = json.loads(xt.PLAN_FILE.read_text())
    assert stored["sha256"] == xt.plan_sha256()
    assert "Smallest detectable effect" in xt.plan_text()
    assert stored["inputs"]["candidate"]["xg_weights"] == list(xt.CANDIDATE["xg_weights"])


def test_the_warm_up_counts_earlier_days_only():
    m = pd.DataFrame({"league": "E2", "season": 2026, "result": "H",
                      "date": pd.to_datetime(["2026-08-01"] * 2 + [f"2026-08-{d:02d}" for d in range(2, 9)]),
                      "home": ["A", "C"] + ["A"] * 7, "away": ["B", "D"] + ["B"] * 7})
    w = xt.warmed(m, warm=5)
    assert not w[:6].any() and w[6:].all()          # from the 6th A-B meeting on: 5 or more before


def test_coverage_and_the_verdict():
    m = pd.DataFrame({"league": ["E2"] * 20 + ["EC"] * 20, "season": 2026, "result": "H",
                      "hxg": [1.0] * 19 + [None] + [None] * 20, "axg": [0.5] * 40})
    cov = xt.coverage(m)
    assert cov["E2 2026"]["qualifies"] and not cov["EC 2026"]["qualifies"]
    rng = np.random.default_rng(1)
    n = 2000
    p = rng.dirichlet([3, 2, 3], n)
    r = pd.DataFrame({"league": "E2", "season": 2026, "date": pd.date_range("2026-08-01", periods=n, freq="6h"),
                      "result": rng.choice(["H", "D", "A"], n), "hg": 1, "ag": 1})
    for c, k in zip(["p_h", "p_d", "p_a"], range(3)):
        r[f"base_{c}"] = p[:, k]
        r[f"cand_{c}"] = p[:, k]
    r["base_p_o25"] = r["cand_p_o25"] = 0.5
    same = xt.judge(r, cov)
    assert same["pooled"]["mean"] == 0 and same["verdict"] == "FAIL"
    y = r["result"].map(xt.OUTCOME).to_numpy()
    better = r.copy()
    q = 0.9 * p
    q[np.arange(n), y] += 0.1                       # the candidate leans to what happened
    for c, k in zip(["p_h", "p_d", "p_a"], range(3)):
        better[f"cand_{c}"] = q[:, k]
    assert xt.judge(better, cov)["verdict"] == "PASS"
    assert xt.judge(better.head(100), cov)["verdict"] == "FAIL (too few rows)"


def test_it_will_not_look_before_the_date_or_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(xt, "OUT", tmp_path / "xg_form_test.json")
    monkeypatch.setattr(xt.sd, "load_matches", lambda **_: pd.DataFrame(
        {"league": [], "season": [], "result": [], "hxg": [], "axg": []}))
    with pytest.raises(SystemExit, match="not yet"):
        xt.main([])
    (tmp_path / "xg_form_test.json").write_text("{}")
    with pytest.raises(SystemExit, match="runs once"):
        xt.main([])


def test_the_shipped_ratings_ignore_expected_goals_unless_asked():
    assert sr.DEFAULTS["xg_weights"] is None
