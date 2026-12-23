"""F1-17: blocking tests may read files this suite's run rewrites only for
the reasons in READS (shared/data_reads.py); a test that checks a stored
number still reproduces is marked snapshot."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import data_reads  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "snapshot: checks that a number stored in a file the run rewrites still "
                   "reproduces - reported by the runner, never a gate")


# This suite runs in update-dataset.yml AFTER the sync, on purpose: "verify
# the dataset still loads and ratings are consistent" - it is the gate on
# what the sync wrote, so the files it syncs are read here as that guard.
_GUARD = "the data this run syncs, read as input: the post-sync test step exists to guard what the sync wrote"
READS = {
    "engine/data/UFC_with_mmr_rebuilt_dedup.csv": _GUARD,
    "engine/data/odds.csv": _GUARD,
    "engine/data/odds_cache.json": _GUARD,
    "engine/data/prediction_history.json": "the pick log: a guard on what the run writes",
    "engine/data/fighter_aliases.json": _GUARD,
    "engine/data/greco_backfill.json": _GUARD,
    "engine/data/method_price.json": _GUARD,
    "engine/data/world_bouts.csv.gz": _GUARD,
    "engine/data/sherdog_records.jsonl.gz": _GUARD,
    "engine/data/sherdog_ufc_records.jsonl.gz": _GUARD,
    "engine/data/fighter_profiles.jsonl.gz": _GUARD,
    "engine/data/ufc_rounds.csv.gz": _GUARD,
    "engine/data/_test_odds_roundtrip.csv": "a test's own scratch file, written and read back by that test",
    "engine/tests/fixtures/*": "recorded source pages, read as the parsers' input (rewritten only by probe modes)",
}
# Committed only by the manual experiment and backtest modes - never by a
# scheduled run - so a test may check what they hold.
SKIP = {"engine/experiments/": "written only by a manual experiment or backtest dispatch, never on a schedule"}
data_reads.install(globals(), ".github/workflows/update-dataset.yml", READS, SKIP)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _odds_history_in_tmp(tmp_path, monkeypatch):
    """F1-04: a test never adds to engine/data/odds_history."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import odds_cache
    import odds_provider
    monkeypatch.setattr(odds_cache, "HISTORY", tmp_path / "odds_history")
    # D1-01 / D1-04: nor to the snapshot log or the sharp-book check.
    monkeypatch.setattr(odds_cache, "SNAPSHOTS", tmp_path / "odds_snapshots.csv")
    monkeypatch.setattr(odds_provider, "SHARP_CHECK", tmp_path / "sharp_books_check.json")
