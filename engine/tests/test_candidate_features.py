"""experiments/candidate_features.py: the pre-registered test of six
candidate feature groups.

The plan is hashed and registered before the runner existed, so these check
that it has not moved and that the runner keeps its promises without
fitting anything: it refuses a changed plan and an existing result, it reads
the other modules' columns only through the registered contract, it records
a missing or blocked module instead of guessing, it catches a module that
reads the future, and it applies the registered ship rule and selection as
written.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from experiments import candidate_features as cf  # noqa: E402


# --- the plan --------------------------------------------------------------

def test_the_registered_plan_is_the_plan_in_the_docstring():
    registered = json.loads(cf.PLAN_FILE.read_text())
    assert registered["sha256"] == cf.plan_sha256()
    text = " ".join(cf.plan_text().split())
    for rule in ("the model-only delta's upper bound is < 0",
                 "the blend delta's mean is <= 0 and its upper bound is <= +0.002",
                 "alpha = 0.05/7", "4,000 draws, seed 0", "Model seed 42",
                 "2023, 2024, 2025 and 2026", "first_year = 2023",
                 "function columns(archive) -> DataFrame aligned to the archive's rows",
                 "arm A6 is recorded as blocked, not run",
                 cf.INPUTS["archive"][1], cf.INPUTS["odds"][1], cf.INPUTS["rounds"][1],
                 "2,088 fights", "1,005 of them priced", "before 2025-01-01"):
        assert rule in text, rule
    assert (cf.FAMILY, cf.DRAWS, cf.BOOT_SEED, cf.MODEL_SEED, cf.BLEND_MARGIN) == (7, 4000, 0, 42, 0.002)
    assert cf.ALPHA == pytest.approx(0.05 / 7)
    assert cf.HELD_OUT_YEARS == (2023, 2024, 2025, 2026) and cf.FIRST_YEAR == 2023
    assert (cf.HELD_OUT_FIGHTS, cf.PRICED_FIGHTS, cf.N_BASE) == (2088, 1005, 126)
    assert cf.ARMS == ("A1", "A2", "A3", "A4", "A5", "A6", "ALL")


def test_the_registered_feature_names_are_the_built_ones():
    import candidate_features_build as cb
    text = " ".join(cf.plan_text().split())
    for names in cb.GROUP_FEATURES.values():
        for name in names:
            assert name in text, name
    assert (cb.MIN_OPP_BOUTS, cb.LATE_RATIO_CLIP, cb.RECENT_MONTHS, cb.ACTIVITY_MONTHS) == (2, 3.0, 18, 24)


def test_check_plan_registers_once_and_refuses_a_changed_plan(tmp_path):
    sidecar = tmp_path / "plan.sha256"
    first = cf.check_plan(sidecar)
    assert cf.check_plan(sidecar)["sha256"] == first["sha256"] == cf.plan_sha256()
    moved = cf.__doc__.replace("+0.002", "+0.003", 1)
    assert cf.plan_text(moved) != cf.plan_text()
    with pytest.raises(SystemExit):
        cf.check_plan(sidecar, doc=moved)
    assert cf.check_plan(sidecar, doc=cf.__doc__ + "\n  * a later note\n")["sha256"] == first["sha256"]


# --- what main() refuses ---------------------------------------------------

def _no_run(*a, **k):
    raise AssertionError("the runner must not start")


def test_main_refuses_to_overwrite_a_result(tmp_path, monkeypatch, capsys):
    done = tmp_path / "candidate_features.json"
    done.write_text("{}")
    monkeypatch.setattr(cf, "OUT", done)
    monkeypatch.setattr(cf, "ROWS_OUT", tmp_path / "rows.csv.gz")
    monkeypatch.setattr(cf, "run", _no_run)
    assert cf.main([]) == 1
    assert "already holds" in capsys.readouterr().out
    assert done.read_text() == "{}"


def test_main_refuses_a_moved_plan(tmp_path, monkeypatch):
    sidecar = tmp_path / "plan.sha256"
    sidecar.write_text(json.dumps({"sha256": "0" * 64, "registered_at": "then"}))
    monkeypatch.setattr(cf, "PLAN_FILE", sidecar)
    monkeypatch.setattr(cf.check_plan, "__defaults__", (sidecar, None))
    monkeypatch.setattr(cf, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(cf, "ROWS_OUT", tmp_path / "rows.csv.gz")
    monkeypatch.setattr(cf, "run", _no_run)
    with pytest.raises(SystemExit, match="changed since it was registered"):
        cf.main([])
    with pytest.raises(SystemExit, match="changed since it was registered"):
        cf.main(["--dry-run", "--out", str(tmp_path / "dry.json")])


def test_the_registered_run_takes_no_options_and_a_dry_run_never_writes_the_result(tmp_path, monkeypatch):
    monkeypatch.setattr(cf, "run", _no_run)
    monkeypatch.setattr(cf, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(cf, "ROWS_OUT", tmp_path / "rows.csv.gz")
    with pytest.raises(SystemExit, match="no options"):
        cf.main(["--years", "2026"])
    with pytest.raises(SystemExit, match="never writes"):
        cf.main(["--dry-run", "--out", str(tmp_path / "out.json")])
    with pytest.raises(SystemExit, match="needs --out"):
        cf.main(["--dry-run"])


def test_inputs_are_read_only_from_the_registered_bytes(monkeypatch, tmp_path):
    data, source = cf.registered_bytes("odds")
    assert cf.sha256_bytes(data) == cf.INPUTS["odds"][1]
    assert source in ("working copy", f"git {cf.INPUTS['odds'][2][:12]}")
    monkeypatch.setitem(cf.INPUTS, "odds", ("engine/data/odds.csv", "f" * 64, cf.INPUTS["odds"][2]))
    with pytest.raises(SystemExit, match="not the registered input"):
        cf.registered_bytes("odds")


# --- the contract modules --------------------------------------------------

ARCHIVE = pd.DataFrame({"fight_id": ["a", "b", "c"],
                        "date": ["2024-06-01", "2025-03-01", "2025-09-01"],
                        "r_id": ["x", "y", "x"], "b_id": ["y", "z", "z"]},
                       index=[10, 11, 12])


def _module(tmp_path, name, body):
    (tmp_path / f"{name}.py").write_text(body)
    return cf.read_module(name, ARCHIVE, directory=tmp_path)


def test_a_missing_module_is_not_built(tmp_path):
    status, cols, module, info = cf.read_module("candidate_nowhere", ARCHIVE, directory=tmp_path)
    assert (status, cols, module) == ("not built", None, None)


@pytest.mark.parametrize("body", [
    "BLOCKED = 'fighting_out_of covers 12% of fighters'\ndef columns(a):\n    raise AssertionError\n",
    "def blocked():\n    return 'too little coverage'\ndef columns(a):\n    raise AssertionError\n",
    "class CoverageBlocked(Exception):\n    pass\ndef columns(a):\n    raise CoverageBlocked('thin')\n",
    "def columns(a):\n    return None\n",
])
def test_a_module_that_reports_itself_blocked_is_blocked(tmp_path, body):
    status, cols, _, info = _module(tmp_path, "candidate_home", body)
    assert status == "blocked" and cols is None and info["reason"]


@pytest.mark.parametrize("body, why", [
    ("import pandas as pd\ndef columns(a):\n    return pd.DataFrame({'r_home': [1.0, 0.0]})\n",
     "not aligned"),
    ("import pandas as pd\ndef columns(a):\n    return pd.DataFrame({'r_home': [1.0] * len(a)}, index=a.index)\n",
     "twin"),
    ("import pandas as pd\ndef columns(a):\n"
     "    return pd.DataFrame({'r_home': ['yes'] * len(a), 'b_home': [0.0] * len(a)}, index=a.index)\n",
     "numeric"),
    ("def columns(a):\n    raise KeyError('fighting_out_of')\n", "raised KeyError"),
])
def test_a_module_that_breaks_the_contract_is_not_run(tmp_path, body, why):
    status, cols, _, info = _module(tmp_path, "candidate_debut", body)
    assert status == "contract not met" and cols is None
    assert why in info["reason"]


def test_a_module_that_keeps_the_contract_is_read_and_hashed(tmp_path):
    body = ("import numpy as np, pandas as pd\n"
            "def columns(a):\n"
            "    return pd.DataFrame({'r_pro_bouts': [3, 5, np.nan], 'b_pro_bouts': [1, 2, 3],\n"
            "                         'r_pro_known': [1, 1, 0], 'b_pro_known': [1, 1, 1]},\n"
            "                        index=a.index)\n")
    status, cols, module, info = _module(tmp_path, "candidate_debut", body)
    assert status == "built"
    assert list(cols.columns) == ["r_pro_bouts", "b_pro_bouts", "r_pro_known", "b_pro_known"]
    assert info["source_sha256"] == cf.sha256_bytes((tmp_path / "candidate_debut.py").read_bytes())
    assert len(info["output_sha256"]) == 64
    assert cf.truncation_check(module.columns, ARCHIVE, cols)["ok"] is False   # reads a fixed list
    assert cf.read_activity_hook(module, ARCHIVE)[0] == "UFC only"


def test_the_activity_hook_is_read_only_when_it_keeps_its_contract(tmp_path):
    body = ("import pandas as pd\n"
            "def columns(a):\n    return None\n"
            "def activity_columns(a):\n"
            "    return pd.DataFrame({'r_pro_bouts_24m': 1.0, 'b_pro_bouts_24m': 2.0}, index=a.index)\n")
    (tmp_path / "candidate_debut.py").write_text(body)
    module = cf.load_module("candidate_debut", tmp_path)
    state, cols, info, fn = cf.read_activity_hook(module, ARCHIVE)
    assert state == "UFC and pro" and list(cols.columns) == ["r_pro_bouts_24m", "b_pro_bouts_24m"]
    assert cf.truncation_check(fn, ARCHIVE, cols)["ok"]
    bad = body.replace("'b_pro_bouts_24m'", "'b_other'")
    (tmp_path / "candidate_debut.py").write_text(bad)
    assert cf.read_activity_hook(cf.load_module("candidate_debut", tmp_path), ARCHIVE)[0] == "UFC only"


def test_the_truncation_check_catches_a_column_that_reads_the_future():
    def honest(a):
        d = pd.to_datetime(a["date"])
        return pd.DataFrame({"r_n": [float((d < x).sum()) for x in d],
                             "b_n": [0.0] * len(a)}, index=a.index)

    def leaky(a):
        return pd.DataFrame({"r_n": [float(len(a))] * len(a), "b_n": 0.0}, index=a.index)

    assert cf.truncation_check(honest, ARCHIVE)["ok"]
    caught = cf.truncation_check(leaky, ARCHIVE)
    assert not caught["ok"] and caught["columns_differing"] == ["r_n"]


def test_contract_columns_become_features_that_mirror_under_the_swap():
    import candidate_features_build as cb
    cols = pd.DataFrame({"r_home": [1.0, 0.0], "b_home": [0.0, np.nan],
                         "r_home_known": [1.0, 1.0], "b_home_known": [1.0, 0.0]})
    listed = cf.group_matrices({"A6": cols}, np.zeros(2))["A6"]
    swapped = cf.group_matrices({"A6": cb.exchange(cols)}, np.zeros(2))["A6"]
    assert list(listed.columns) == ["a6_r_home", "a6_b_home", "a6_home_diff",
                                    "a6_r_home_known", "a6_b_home_known"]
    assert np.allclose(swapped["a6_home_diff"], -listed["a6_home_diff"], equal_nan=True)
    assert np.allclose(swapped["a6_r_home"], listed["a6_b_home"], equal_nan=True)


def test_the_activity_hook_adds_its_columns_to_a3():
    import candidate_features_build as cb
    own = pd.DataFrame({f"{c}_{n}": [np.nan, np.nan] for c in cb.CORNERS for n in cb.CORNER_COLUMNS})
    own["r_a3_ufc_bouts_24m"], own["b_a3_ufc_bouts_24m"] = [2.0, 0.0], [1.0, 3.0]
    pro = pd.DataFrame({"r_pro_bouts_24m": [4.0, np.nan], "b_pro_bouts_24m": [1.0, 2.0]})
    a3 = cf.group_matrices({"A1-A4": own, "A3_pro": pro}, np.zeros(2))["A3"]
    assert list(a3.columns) == ["a3_ufc_bouts_24m_diff", "a3_ufc_bouts_24m_level",
                                "a3_pro_bouts_24m_diff", "a3_pro_bouts_24m_known"]
    assert a3["a3_pro_bouts_24m_known"].tolist() == [1.0, 0.0]
    assert a3["a3_pro_bouts_24m_diff"].iloc[0] == 3.0 and np.isnan(a3["a3_pro_bouts_24m_diff"].iloc[1])


def test_the_arms_are_the_base_plus_each_group_and_all_that_run():
    frame = {"base": ["f1", "f2"], "groups": {"A1": ["a1"], "A2": ["a2"], "A4": ["a4"]}}
    status = {"A1": "run", "A2": "run", "A3": "not point in time", "A4": "run",
              "A5": "not built", "A6": "blocked"}
    arms, run = cf.arm_columns(frame, status)
    assert run == ["A1", "A2", "A4"]
    assert arms == {"baseline": ["f1", "f2"], "A1": ["f1", "f2", "a1"], "A2": ["f1", "f2", "a2"],
                    "A4": ["f1", "f2", "a4"], "ALL": ["f1", "f2", "a1", "a2", "a4"]}


# --- the ship rule and the selection ---------------------------------------

def _cmp(mean, high):
    return {"delta": {"log_loss": {"mean": mean, "low": mean - 0.01, "high": high}}}


@pytest.mark.parametrize("model_high, blend_mean, blend_high, expected", [
    (-0.0001, -0.001, 0.0019, (True, True, True)),
    (0.0, -0.001, 0.0019, (False, True, False)),        # upper bound must be BELOW zero
    (-0.001, 0.0001, 0.001, (True, False, False)),      # blend mean above zero
    (-0.001, -0.001, 0.0021, (True, False, False)),     # blend bound above +0.002
    (-0.001, 0.0, 0.002, (True, True, True)),           # both blend limits inclusive
    (float("nan"), -0.001, 0.001, (False, True, False)),
])
def test_the_ship_rule_is_the_registered_one(model_high, blend_mean, blend_high, expected):
    rule = cf.passes(_cmp(-0.005, model_high), _cmp(blend_mean, blend_high))
    assert (rule["a"], rule["b"], rule["pass"]) == expected


def test_no_priced_fights_is_no_blend_pass():
    assert cf.passes(_cmp(-0.005, -0.001), None)["pass"] is False


def _result(mean, ok):
    return {"model": _cmp(mean, -0.001 if ok else 0.001),
            "rule": {"a": ok, "b": ok, "pass": ok}}


def test_selection_takes_all_only_when_it_beats_the_best_single_passer():
    results = {"A1": _result(-0.004, True), "A2": _result(-0.006, True),
               "A3": _result(-0.009, False), "ALL": _result(-0.005, True)}
    v = cf.select(results)
    assert v["ship"] == "A2" and v["passed"] == ["A1", "A2", "ALL"]
    assert v["confirm_later"] == ["A1", "ALL"]
    results["ALL"] = _result(-0.007, True)
    assert cf.select(results)["ship"] == "ALL"
    assert cf.select(results)["confirm_later"] == ["A1", "A2"]


def test_selection_ships_all_alone_or_nothing():
    assert cf.select({"A1": _result(-0.004, False), "ALL": _result(-0.001, True)})["ship"] == "ALL"
    none = cf.select({"A1": _result(-0.004, False), "ALL": _result(-0.005, False)})
    assert none == {"ship": None, "passed": [], "confirm_later": []}
