"""experiments/candidate_home_test.py: A6 on its own, pre-registered.

These check, without fitting anything, that the plan has not moved since
it was registered, that it states the point-in-time caveat and that a pass
alone does not ship, that the runner refuses a moved plan, an existing
result and unpinned profiles, and that it supplies A6 only through the
registered contract.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from experiments import candidate_features as cf  # noqa: E402
from experiments import candidate_home_test as ht  # noqa: E402


def test_the_registered_plan_is_the_plan_in_the_docstring():
    registered = json.loads(ht.PLAN_FILE.read_text())
    assert registered["sha256"] == ht.plan_sha256()


def test_the_profiles_are_pinned_and_read_as_pinned():
    assert len(ht.PROFILES_COMMIT) == 40 and len(ht.PROFILES_SHA256) == 64
    data, _ = ht.profiles_bytes()
    assert cf.sha256_bytes(data) == ht.PROFILES_SHA256


def test_the_plan_keeps_the_level_the_rule_and_the_caveat():
    assert cf.ALPHA == 0.05 / 7
    plan = cf.plan_text(ht.__doc__)
    for words in ("0.05/7", "4,000", "seed 0", "+0.002", "2,088", "1,005", "1e-5",
                  "NOT POINT IN TIME", "does\n  NOT ship A6", "at least 50%"):
        assert words in plan


def test_a_pass_alone_never_ships():
    import inspect
    src = inspect.getsource(ht.run)
    assert '"ship": None' in src and '"ship": "A6"' not in src


def test_main_refuses_a_moved_plan(tmp_path, monkeypatch):
    sidecar = tmp_path / "plan.sha256"
    sidecar.write_text(json.dumps({"sha256": "0" * 64, "registered_at": "then"}))
    monkeypatch.setattr(ht.check_plan, "__defaults__", (sidecar,))
    monkeypatch.setattr(ht, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(ht, "ROWS_OUT", tmp_path / "rows.csv.gz")
    monkeypatch.setattr(ht, "run", lambda: pytest.fail("ran with a moved plan"))
    with pytest.raises(SystemExit, match="changed since it was registered"):
        ht.main([])


def test_main_never_overwrites_a_result(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    out.write_text("{}")
    monkeypatch.setattr(ht, "OUT", out)
    monkeypatch.setattr(ht, "ROWS_OUT", tmp_path / "rows.csv.gz")
    monkeypatch.setattr(ht, "run", lambda: pytest.fail("ran over a result"))
    assert ht.main([]) == 1
    assert out.read_text() == "{}"


def test_unpinned_profiles_are_refused(tmp_path, monkeypatch):
    (tmp_path / "engine" / "data").mkdir(parents=True)
    (tmp_path / ht.PROFILES_PATH).write_bytes(b"not the pinned file")
    with pytest.raises(SystemExit, match="not the pinned file"):
        ht.profiles_bytes(repo=tmp_path)


def test_a6_pairs_keeps_the_corners_and_drops_the_differences(monkeypatch):
    import candidate_home
    archive = pd.DataFrame({"fight_id": ["a", "b"]})
    full = pd.DataFrame({"r_home": [1.0, 0.0], "r_home_known": [1, 1],
                         "b_home": [0.0, None], "b_home_known": [1, 0],
                         "home_diff": [1.0, None], "home_known_both": [1, 0]},
                        index=archive.index)
    monkeypatch.setattr(candidate_home, "columns", lambda a, p: full)
    got = ht.a6_pairs(archive, [])
    assert list(got.columns) == ["r_home", "r_home_known", "b_home", "b_home_known"]
    assert cf.contract_problem(full, archive) is not None
    assert cf.contract_problem(got, archive) is None
