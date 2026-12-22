"""F1-16: the weekly delay table matches runs to cron slots in order."""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_delays as rd  # noqa: E402

UTC = timezone.utc


def test_cron_fields_and_in_order_matching():
    tue = rd.parse_cron("17 14-18 * * TUE")
    assert rd.matches(tue, datetime(2026, 12, 22, 15, 17, tzinfo=UTC))
    assert not rd.matches(tue, datetime(2026, 12, 23, 15, 17, tzinfo=UTC))
    xmas = rd.parse_cron("17 8 20-31 12 *")
    assert rd.matches(xmas, datetime(2026, 12, 21, 8, 17, tzinfo=UTC))
    every3 = rd.parse_cron("7 */3 * * *")
    assert rd.matches(every3, datetime(2026, 12, 22, 15, 7, tzinfo=UTC))
    slots = rd.slots_between([rd.parse_cron("17 7 * * SUN"), rd.parse_cron("37 11 * * *")],
                             datetime(2026, 12, 20, 0, tzinfo=UTC), datetime(2026, 12, 20, 17, tzinfo=UTC))
    runs = [datetime(2026, 12, 20, 13, 30, tzinfo=UTC), datetime(2026, 12, 20, 16, 17, tzinfo=UTC)]
    # Two late runs: the first is the 07:17 slot's, not the 11:37 one's.
    assert [s.strftime("%H:%M") for s in rd.assign(slots, runs)] == ["07:17", "11:37"]
