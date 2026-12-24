"""Shared setup for the soccer engine's tests."""

import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "snapshot: checks the health of the committed football-data.co.uk snapshot, "
                   "which depends on the site's publishing clock - reported by the runner, never a gate")


# F1-17: blocking tests may read files this suite's run rewrites only for
# the reasons below (shared/data_reads.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import data_reads  # noqa: E402

READS = {
    # Written only by the probe modes: the feeds' own recorded answers, read
    # as the parsers' input. A probe that records a shape the parsers cannot
    # read is a feed the predict run cannot read either - a guard on what the
    # runs write, not a stored result.
    "soccer/engine/tests/fixtures/feeds/*": "the feeds' recorded answers, read as the parsers' input",
    # test_soccer_data's snapshot check: one file per league and season, and
    # the archive loads with unique match ids - what the sync must write.
    "soccer/data/matches/*": "the match archive, read for its layout and unique ids: a guard on what the sync writes",
}
data_reads.install(globals(), ".github/workflows/soccer.yml", READS)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _espn_prices_in_tmp(tmp_path, monkeypatch):
    """F1-06 (and E1-04): a test's sync keeps ESPN's and football-data.co.uk's
    prices beside it, never in the repository's soccer/data/odds_history."""
    import soccer_data
    import soccer_feed
    monkeypatch.setattr(soccer_feed, "PRICES", tmp_path / "odds_history")
    # E1-04: and football-data.co.uk's fixture prices the same way.
    monkeypatch.setattr(soccer_data, "PRICES", tmp_path / "odds_history")


@pytest.fixture(autouse=True)
def _espn_goals_in_tmp(tmp_path, monkeypatch):
    """A test's run never asks ESPN for a match summary, never writes
    soccer/data/espn_goals, and reads no goal test's result file unless it
    names one (soccer_goals.attach's results=)."""
    import espn_goals
    import soccer_goals

    def no_network(url):
        raise ConnectionError("no network in the tests")
    monkeypatch.setattr(espn_goals, "OUT", tmp_path / "espn_goals")
    monkeypatch.setattr(espn_goals, "get", no_network)
    monkeypatch.setattr(soccer_goals, "FIRST_GOAL_TEST", tmp_path / "no_first_goal_test.json")
    monkeypatch.setattr(soccer_goals, "SCORERS_TEST", tmp_path / "no_scorers_test.json")
    monkeypatch.setattr(soccer_goals, "SCORERS_V2_TEST", tmp_path / "no_scorers_v2_test.json")
