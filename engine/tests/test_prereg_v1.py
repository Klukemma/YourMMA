"""G1-01 / G1-04 (b) / G1-19: shared/prereg_v1.py, the pre-registration
helper for new tests. Every check runs in a throwaway git repository."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))
import prereg_v1 as pr  # noqa: E402

DOC = """A test.

PRE-REGISTERED PLAN - written today.
  The rule: PASS if the mean is below zero.
  Smallest detectable effect: 0.01.

POST-REGISTRATION NOTES - none yet.
"""


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "data").mkdir(parents=True)
    (r / "data" / "games.csv").write_text("a,b\n1,2\n")
    (r / "data" / "log.json").write_text("{}\n")
    _git(r, "init", "-q")
    _git(r, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    _git(r, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "inputs")
    return r


def _test(repo, doc=DOC, **kw):
    kw.setdefault("inputs", {"games": pr.from_git("data/games.csv"), "log": "data/log.json"})
    return pr.Test(repo / "exp" / "my_test.py", doc, root=repo, **kw)


@pytest.fixture()
def registered(repo):
    (repo / "exp").mkdir()
    t = _test(repo)
    t.register()
    return t


def test_register_pins_the_plan_with_the_helper_and_each_input_at_its_commit(registered, repo):
    stored = json.loads(registered.sha_file.read_text())
    assert registered.sha_file.name == "my_test_plan.sha256"
    assert stored["sha256"] == pr.plan_sha256(DOC) != pr.sha256_bytes(pr.plan_text(DOC).encode())
    assert stored["helper"] == {"file": "shared/prereg_v1.py", "sha256": pr.helper_sha256()}
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert stored["inputs"]["games"]["commit"] == head and stored["inputs"]["games"]["from_git"] is True
    assert stored["inputs"]["log"]["from_git"] is False
    assert registered.check()["sha256"] == stored["sha256"]
    with pytest.raises(pr.Refused, match="registered once"):
        registered.register()


def test_it_refuses_a_moved_plan(registered, repo):
    moved = _test(repo, doc=DOC.replace("below zero", "at or below zero"))
    with pytest.raises(pr.Refused, match="plan has changed"):
        moved.check()


def test_it_refuses_a_moved_input_unless_git_can_supply_the_registered_bytes(registered, repo):
    (repo / "data" / "games.csv").write_text("a,b\n9,9\n")           # a workflow rewrote it
    data, where = registered.read("games")
    assert data == b"a,b\n1,2\n" and where.startswith("git ")
    assert registered.check()
    (repo / "data" / "log.json").write_text('{"x": 1}\n')           # a strict input moved
    with pytest.raises(pr.Refused, match="log: data/log.json has moved"):
        registered.check()
    (repo / "data" / "log.json").write_text("{}\n")
    stored = json.loads(registered.sha_file.read_text())
    stored["inputs"]["games"]["commit"] = "0" * 40                   # history that cannot supply it
    registered.sha_file.write_text(json.dumps(stored))
    with pytest.raises(pr.Refused, match="cannot supply the registered bytes"):
        registered.check()


def test_it_refuses_a_second_run(registered):
    v = pr.verdict(True, "PASS if the mean is below zero", {"mean": -0.02})
    registered.write_result(v, {"n": 10})
    with pytest.raises(pr.Refused, match="runs once"):
        registered.check()
    with pytest.raises(pr.Refused, match="not overwritten"):
        registered.write_result(v, {"n": 11})


def test_it_refuses_a_changed_helper(registered, monkeypatch):
    monkeypatch.setattr(pr, "helper_sha256", lambda: "f" * 64)
    with pytest.raises(pr.Refused, match="prereg_v2"):
        registered.check()


def test_the_result_has_one_layout(registered):
    v = pr.verdict(False, "PASS if the mean is below zero", {"mean": 0.01, "n": float("nan")})
    out = json.loads(registered.write_result(v, {"by_year": [1, 2]}).read_text())
    assert set(out) == {"verdict", "body", "plan_sha256", "helper_sha256", "registered_at", "inputs",
                        "not_before", "generated", "plan"}
    assert out["verdict"] == {"verdict": "FAIL", "pass": False, "rule": "PASS if the mean is below zero",
                              "primary": {"mean": 0.01, "n": None}, "reason": None}
    assert out["plan"] == pr.plan_text(DOC)
    assert pr.not_run("too few rows", "r")["verdict"] == "NOT RUN"


def test_a_forward_test_refuses_before_its_horizon(repo):
    (repo / "exp").mkdir()
    t = _test(repo, inputs={}, not_before="2028-01-10")
    t.register()
    from datetime import datetime, timezone
    with pytest.raises(pr.Refused, match="on or after 2028-01-10"):
        t.check(now=datetime(2028, 1, 9, 23, tzinfo=timezone.utc))
    assert t.check(now=datetime(2028, 1, 10, tzinfo=timezone.utc))


def test_register_refuses_an_uncommitted_input_and_a_plan_without_its_detectable_effect(repo):
    (repo / "exp").mkdir()
    (repo / "data" / "games.csv").write_text("a,b\n3,4\n")
    with pytest.raises(pr.Refused, match="commit data/games.csv first"):
        _test(repo).register()
    with pytest.raises(pr.Refused, match="Smallest detectable effect"):
        _test(repo, doc=DOC.replace("Smallest detectable effect", "Power"), inputs={}).register()


def test_g1_04_a_parlay_gate_states_its_null_failure_rate_at_twenty_percent_or_under(repo):
    (repo / "exp").mkdir()
    gate = DOC.replace("Smallest", "Secondary gate: the parlay legs' log loss.\n  Smallest")
    with pytest.raises(pr.Refused, match="Null failure rate"):
        _test(repo, doc=gate, inputs={}).register()
    with pytest.raises(pr.Refused, match="35% of the time"):
        _test(repo, doc=gate.replace("Smallest", "Null failure rate: 35% (2,000 draws).\n  Smallest"),
              inputs={}).register()
    ok = _test(repo, doc=gate.replace("Smallest", "Null failure rate: 4.5% (2,000 draws).\n  Smallest"), inputs={})
    assert ok.register()


def test_g1_04_the_null_failure_rate_swaps_whole_groups():
    always = pr.null_failure_rate(lambda swapped: True, range(10), draws=200)
    assert always["rate"] == 0 and always["groups"] == 10
    # fails whenever any group is swapped: only the draws that swap none pass
    any_swap = pr.null_failure_rate(lambda swapped: not swapped, range(3), draws=4000, seed=1)
    assert abs(any_swap["rate"] - (1 - 0.5 ** 3)) < 0.02
    assert pr.null_failure_rate(lambda s: 0 in s, range(5), seed=7) == pr.null_failure_rate(lambda s: 0 in s, range(5), seed=7)


def test_g1_19_the_placebo_keeps_who_is_missing_and_shuffles_the_values():
    v = pd.DataFrame({"r_home": [1.0, np.nan, 0.0, 1.0, np.inf, 0.0, 1.0],
                      "b_tz": [3.0, 2.0, np.nan, np.nan, 5.0, 1.0, 0.0]}, index=list("abcdefg"))
    p = pr.placebo(v, seed=3)
    assert list(p.index) == list(v.index)
    for c in v.columns:
        known = np.isfinite(v[c].to_numpy(float))
        assert (np.isfinite(p[c].to_numpy(float)) == known).all()
        assert sorted(p[c].to_numpy(float)[known]) == sorted(v[c].to_numpy(float)[known])
    assert pr.placebo(v, seed=3).equals(p)


def test_g1_19_the_canary_must_fire_and_the_placebo_is_read_not_gated():
    assert pr.canary_check(-0.2, -0.15, 0.05)["fired"]
    with pytest.raises(pr.CanaryDidNotFire):
        pr.canary_check(-0.01, 0.002, 0.05)
    c = pr.canary_values([0, 1, 1, 0], seed=0)
    assert len(c) == 4 and (c[1] + c[2]) / 2 > (c[0] + c[3]) / 2
    assert "which rows have a value" in pr.placebo_reading(-0.004, -0.003)["reading"]
    assert "in the values" in pr.placebo_reading(-0.004, -0.0005)["reading"]
    assert pr.placebo_reading(0.001, -0.002)["ratio"] is None
