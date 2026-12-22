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
