"""G1-20: shared/expected_range.py - the exact range of right picks the
logged chances expected, and the word the export chooses."""
import itertools
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))
import expected_range as er  # noqa: E402


def test_the_distribution_is_the_exact_poisson_binomial():
    ps = [0.9, 0.6, 0.3]
    pmf = er.distribution(ps)
    brute = [0.0] * 4
    for hits in itertools.product((0, 1), repeat=3):
        brute[sum(hits)] += math.prod(p if h else 1 - p for p, h in zip(ps, hits))
    assert pmf == pytest.approx(brute) and sum(pmf) == pytest.approx(1)


@pytest.mark.parametrize("ps", [[0.7] * 14, [0.55, 0.62, 0.81, 0.9, 0.51] * 26, [0.5] * 3])
def test_each_tail_holds_at_most_five_percent_and_the_range_at_least_ninety(ps):
    lo, hi, miss = er.central_range(ps)
    pmf = er.distribution(ps)
    below, above = sum(pmf[:lo]), sum(pmf[hi + 1:])
    assert below <= 0.05 + 1e-12 and above <= 0.05 + 1e-12
    assert miss == pytest.approx(below + above) and 1 - miss >= 0.9 - 1e-12
    # one more count on either side would break a tail's limit
    if lo > 0:
        assert sum(pmf[:lo + 1]) > 0.05
    if hi < len(pmf) - 1:
        assert sum(pmf[hi:]) > 0.05


def test_the_word_matches_the_numbers():
    chances = [0.7] * 130
    lo, hi, _ = er.central_range(chances)
    for right, word in ((lo, "inside"), (hi, "inside"), (hi + 1, "more than"), (lo - 1, "fewer than")):
        b = er.block([(p, k < right) for k, p in enumerate(chances)], "in the 2026 season")
        assert (b["right"], b["settled"], b["lo"], b["hi"], b["word"]) == (right, 130, lo, hi, word)
        assert b["sentence"] == er.SENTENCES[word] and b["caveat"] == er.CAVEAT
    empty = er.block([], "in the 2027 season")
    assert empty == {"settled": 0, "reason": er.NOTHING, "scope": "in the 2027 season"}


def test_a_sport_whose_replay_missed_says_so(tmp_path):
    f = tmp_path / "replay.json"
    f.write_text(json.dumps({"body": {"by_sport": {"UFC": {"units": 15, "outside": 5, "expected_outside": 1,
                                                           "bound": 2.6, "ok": False}}}}))
    rp = er.replay("UFC", f)
    assert rp["ok"] is False and er.replay("NFL", f) is None and er.replay("UFC", tmp_path / "none") is None
    b = er.block([(0.6, True)] * 30, "this year", replay=rp)
    assert b["caveat"].endswith(er.REPLAY_MISSED) and b["replay"] == rp
    assert er.block([(0.6, True)] * 30, "x", replay=dict(rp, ok=True))["caveat"] == er.CAVEAT


def test_a_forward_tests_status_is_its_verdict_once_run_else_when_it_is_judged(tmp_path):
    import forward_status
    s = tmp_path / "close_move_forward.py"
    assert forward_status.status(s) is None
    (tmp_path / "close_move_forward_plan.sha256").write_text(json.dumps(
        {"registered_at": "2026-12-23T12:03:26Z", "not_before": "2028-01-15"}))
    assert forward_status.status(s) == {"test": s.name, "status": "registered",
                                        "registered_at": "2026-12-23T12:03:26Z", "judged_on_or_after": "2028-01-15"}
    (tmp_path / "close_move_forward.json").write_text(json.dumps(
        {"verdict": {"verdict": "FAIL", "primary": {"z": 0.4}, "reason": None}, "generated": "2028-01-15T09:00:00Z"}))
    assert forward_status.status(s)["verdict"] == "FAIL" and forward_status.status(s)["primary"] == {"z": 0.4}
