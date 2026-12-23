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


def test_the_run_is_the_registered_plans_and_the_shipped_map_is_its_own():
    """The links block ships exactly when the result says so, with the
    result's coefficients; the live chance is the test's map."""
    import nfl_sgp_links as links
    r = json.loads(slt.OUT.read_text())
    assert r["plan_sha256"] == json.loads(slt.PLAN_FILE.read_text())["sha256"]
    ok = all(r["test"][f"links_minus_{k}"]["hi"] < 0 for k in ("prod", "bin")) and \
        r["live"]["log_loss"]["LINKS"] <= min(r["live"]["log_loss"]["PROD"], r["live"]["log_loss"]["BIN"])
    assert r["verdict"]["ships"] == ok
    b = links.block()
    assert b["ships"] == ok
    if ok:
        assert b["coefficients"] == r["coefficients"]
        t = {"built": True, "kind": "medium", "chance": 0.18,
             "legs": [{"key": "TD:x", "team": "KC"}, {"key": "WIN:KC"}, {"key": "TOTAL:OVER"}]}
        df = pd.DataFrame([dict(kind="medium", prod=0.18, **slt.pair_counts(["TD:x", "WIN:KC", "TOTAL:OVER"],
                                                                           {"TD:x": "KC"}))])
        coef = {k: [v["a"], v["b"]] + [v[c] for c in slt.PAIRS] for k, v in r["coefficients"].items()}
        assert abs(links.linked_chance(t, b) - float(slt.links(coef, df)[0])) < 1e-9
        assert links.linked_chance(dict(t, legs=[{"key": "TD:x"}, {"key": "WIN:KC"}]), b) is None   # no team
