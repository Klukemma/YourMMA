"""The Upsets filter's past record in week.json: nfl_export.upset_record,
the NFL line of engine/experiments/upset_record_test.py read through
shared/upset_record.py."""
import sys
from pathlib import Path

import nfl_export as nx

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared"))
import upset_record as ur  # noqa: E402


def test_week_json_carries_the_nfl_line_in_the_shape_the_app_reads():
    r = nx.upset_record()
    assert r == ur.record("NFL")
    assert set(ur.KEYS) <= set(r) and (r["min_decimal"], r["min_chance"]) == (2.5, 0.3)
    if r["roi"] is None:
        assert r["reason"]
    else:
        assert "closing moneyline" in r["scope"] and r["sentence"].endswith(ur.MARKET)
        assert "+150 or longer" in r["sentence"] and r["roi_lo"] <= r["roi"] <= r["roi_hi"]


def test_the_week_payload_writes_it_at_the_top_level():
    src = (ROOT / "nfl" / "engine" / "nfl_predict.py").read_text()
    week = src[src.index('nx.write("week", {'):src.index('nx.write("teams"')]
    assert '"upset_record": nx.upset_record(),' in week
