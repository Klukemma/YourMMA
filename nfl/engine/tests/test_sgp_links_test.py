"""experiments/sgp_links_test.py (C1-01): the pair counts, the arms, and the
plan registered before any fit."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import sgp_links_test as slt  # noqa: E402


def test_pair_counts_follow_the_plan():
    keys = ["TD:a", "TD:b", "WIN:KC", "TOTAL:OVER"]
    c = slt.pair_counts(keys, {"TD:a": "KC", "TD:b": "LV"})
    assert c == {"n_over": 2, "n_under": 0, "n_own": 1, "n_other": 1, "n_tdtd": 1}
    c = slt.pair_counts(["TD:a", "SPREAD:LV", "TOTAL:UNDER"], {"TD:a": None})
    assert c == {"n_over": 0, "n_under": 1, "n_own": 0, "n_other": 0, "n_tdtd": 0}
    assert slt.pair_counts(["TD:a", "TOTAL:OVER"], {"TD:a": "KC"})["n_own"] == 0     # no result leg


def test_the_bin_arm_is_the_fit_tickets_rate_in_the_tickets_bin():
    fit = pd.DataFrame({"kind": ["small"] * 4, "prod": [0.12, 0.13, 0.31, 0.33], "y": [1, 0, 1, 1]})
    b = slt.fit_bins(fit)
    df = pd.DataFrame({"kind": ["small", "small", "small"], "prod": [0.11, 0.32, 0.55]})
    assert np.allclose(slt.bins(b, df), [0.5, 0.999, 0.75])     # an empty bin falls back to the kind's rate


def test_the_plan_is_registered_and_states_its_power():
    text = " ".join(slt.plan_text().split())
    assert "Smallest detectable effect" in text and "LINKS SHIPS" in text
    assert json.loads(slt.PLAN_FILE.read_text())["sha256"] == slt.plan_sha256()
