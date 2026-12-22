"""F1-17: blocking tests may read files this suite's run rewrites only for
the reasons in READS (shared/data_reads.py); a test that checks a stored
number still reproduces is marked snapshot."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import data_reads  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "snapshot: checks that a number stored in a file the run rewrites still "
                   "reproduces - reported by the runner, never a gate")


READS = {
    "parlays/app/data/sameday.json": "read for its shape only - well-formed, its rule's band, "
                                     "the hard-to-beat caveat: what the run writes, never a stored result",
}
data_reads.install(globals(), ".github/workflows/parlays.yml", READS)
