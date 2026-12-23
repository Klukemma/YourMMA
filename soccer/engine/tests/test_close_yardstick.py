"""E1-11 stage 1's check, on made-up rows: the plan is registered; the
distortions do what they say; a yardstick that is the truth is less noisy
than results and the rule reads the comparisons as the plan says."""
import json

import numpy as np
import pandas as pd

from experiments import close_yardstick as cy


def test_the_plan_is_registered_and_states_its_smallest_detectable_effect():
    stored = json.loads(cy.PLAN_FILE.read_text())
    assert stored["sha256"] == cy.plan_sha256() and "Smallest detectable effect" in cy.plan_text()


def _p(n=500, seed=0):
    return pd.DataFrame(np.random.default_rng(seed).dirichlet([4, 3, 3], n), columns=cy.SIDES)


def test_the_distortions():
    p = _p()
    d = cy.draw_shift(p, 0.01)
    assert np.allclose(d["p_d"], p["p_d"] + 0.01) and np.allclose(d.sum(axis=1), 1)
    assert np.allclose(d["p_h"] / d["p_a"], p["p_h"] / p["p_a"])
    b = cy.beta_shift(p, p, 0.03)
    want = p ** 1.03
    assert np.allclose(b, want.div(want.sum(axis=1), axis=0))


def test_a_true_yardstick_is_less_noisy_and_the_rule_reads_it():
    rng = np.random.default_rng(3)
    n = 20000
    truth = _p(n, 1)
    y = np.array([rng.choice(3, p=r) for r in truth.to_numpy()])
    dates = pd.Series(pd.date_range("2013-08-03", periods=n, freq="30min"))
    c = cy.compare(cy.draw_shift(truth, 0.03), truth, truth, y, dates)
    assert c["noise_ratio"] > 3 and c["yardstick"]["mean"] > 0 and c["yardstick"]["lo"] > 0
    assert cy.fewer(c["n_yardstick"], c["n_results"])
    good = {"noise_ratio": 4.0, "yardstick": {"mean": 0.001, "lo": 0.0005}, "n_yardstick": 100, "n_results": 1000}
    cmp = {"lo_d": good, "dmax": good, "draw +1": good, "draw -1": good, "beta +0.03": good, "beta -0.03": good}
    assert cy.judge(cmp)["verdict"] == "PASS"
    assert cy.judge(dict(cmp, dmax=dict(good, noise_ratio=2.9)))["verdict"] == "FAIL"
    assert cy.judge(dict(cmp, **{"draw -1": dict(good, n_yardstick=None)}))["verdict"] == "FAIL"
    assert cy.judge(dict(cmp, **{"draw -1": dict(good, n_results=None)}))["verdict"] == "PASS"   # results never see it
