"""experiments/candidate_debut_test.py: A5 on its own, pre-registered.

These check, without fitting anything, that the plan has not moved since
it was registered, that the runner refuses a moved plan and an existing
result, and that it supplies A5 only through the registered contract.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from experiments import candidate_debut_test as dt  # noqa: E402
from experiments import candidate_features as cf  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    registered = json.loads(dt.PLAN_FILE.read_text())
    assert registered["sha256"] == dt.plan_sha256()


def test_the_plan_keeps_the_registered_family_level_and_rule():
    assert cf.ALPHA == 0.05 / 7
    plan = cf.plan_text(dt.__doc__)
    for words in ("0.05/7", "4,000", "seed 0", "+0.002", "2,088", "1,005", "1e-5"):
        assert words in plan


def test_a_later_note_does_not_move_the_plan():
    assert cf.plan_sha256(dt.__doc__ + "\n  * a later note\n") == dt.plan_sha256()


def test_main_refuses_a_moved_plan(tmp_path, monkeypatch):
    sidecar = tmp_path / "plan.sha256"
    sidecar.write_text(json.dumps({"sha256": "0" * 64, "registered_at": "then"}))
    monkeypatch.setattr(dt.check_plan, "__defaults__", (sidecar,))
    monkeypatch.setattr(dt, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(dt, "ROWS_OUT", tmp_path / "rows.csv.gz")
    monkeypatch.setattr(dt, "run", lambda: pytest.fail("ran with a moved plan"))
    with pytest.raises(SystemExit, match="changed since it was registered"):
        dt.main([])


def test_main_never_overwrites_a_result(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    out.write_text("{}")
    monkeypatch.setattr(dt, "OUT", out)
    monkeypatch.setattr(dt, "ROWS_OUT", tmp_path / "rows.csv.gz")
    monkeypatch.setattr(dt, "run", lambda: pytest.fail("ran over a result"))
    assert dt.main([]) == 1
    assert out.read_text() == "{}"


def test_a5_pairs_keeps_the_corners_and_drops_the_differences(monkeypatch):
    import candidate_debut
    archive = pd.DataFrame({"fight_id": ["a", "b"]})
    full = pd.DataFrame({"r_pre_bouts": [1.0, 2.0], "b_pre_bouts": [3.0, 4.0],
                         "pre_bouts_diff": [-2.0, -2.0]}, index=archive.index)
    monkeypatch.setattr(candidate_debut, "columns", lambda a: full)
    got = dt.a5_pairs(archive)
    assert list(got.columns) == ["r_pre_bouts", "b_pre_bouts"]
    assert cf.contract_problem(full, archive) is not None
    assert cf.contract_problem(got, archive) is None
