"""Shared fixtures for the NFL engine's tests: the snapshot, loaded once."""

import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import nfl_data as nd  # noqa: E402
import nfl_features as nf  # noqa: E402
import nfl_model as nm  # noqa: E402


@pytest.fixture(scope="session")
def games():
    return nd.load_games()


@pytest.fixture(scope="session")
def team_games():
    return nd.load_team_games()


@pytest.fixture(scope="session")
def qb_games():
    return nd.load_qb_games()


@pytest.fixture(scope="session")
def built(games, team_games, qb_games):
    frame, state = nf.build_with_state(games, team_games, qb_games, nm.ELO)
    return frame, state


@pytest.fixture(autouse=True)
def _odds_history_in_tmp(tmp_path, monkeypatch):
    """F1-04: a test that buys prices from a fixture keeps its history in its
    own folder, never in nfl/data/odds_history."""
    import nfl_odds
    monkeypatch.setattr(nfl_odds, "HISTORY", tmp_path / "odds_history")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "snapshot: checks the health of the committed nflverse snapshot, which "
                   "depends on nflverse's publishing clock - reported by the runner, never a gate")


# F1-17: blocking tests may read files this suite's run rewrites only for
# the reasons below (shared/data_reads.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import data_reads  # noqa: E402

_INPUT = "the nflverse snapshot, read as the model's input: tests check what the code makes of it"
READS = {
    "nfl/data/*.csv.gz": _INPUT,
    "nfl/data/news.json": "the news feed on file, read as input",
    "nfl/data/prediction_history.json": "the pick log: a guard on what the run writes",
    "nfl/data/odds_history/*": "the price ledger, read as input: C1-11 counts the games with an early price",
    # The ticket histories the replay rewrites, read by the run as the
    # meters' input and checked for shape; the one test that checks their
    # numbers still reproduce is marked snapshot (test_nfl_sgp2_backtest).
    "nfl/data/sgp2_backtest.json": "the replay's history, read as the meters' input and for its shape",
    "nfl/data/sgp_backtest.json": "the replay's history, read as the meters' input and for its shape",
    "nfl/app/data/week.json": "read for its shape only: an older week still draws",
    "nfl/app/data/weeks/*": "the past weeks' full cards, read for their shape only: every archived week still draws",
}
data_reads.install(globals(), ".github/workflows/nfl.yml", READS)
