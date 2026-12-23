"""The Upsets filter's past record in matches.json: soccer_export.upset_record,
the soccer line of engine/experiments/upset_record_test.py read through
shared/upset_record.py."""
import sys
from pathlib import Path

import soccer_export as sx

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared"))
import upset_record as ur  # noqa: E402


def test_matches_json_carries_the_soccer_line_in_the_shape_the_app_reads():
    r = sx.upset_record()
    assert r == ur.record("soccer")
    assert set(ur.KEYS) <= set(r) and (r["min_decimal"], r["min_chance"]) == (2.5, 0.3)
    if r["roi"] is None:
        assert r["reason"]
    else:
        assert "closing market average" in r["scope"] and r["sentence"].endswith(ur.MARKET)
        assert "home or away underdogs at 2.50 or more" in r["sentence"] and r["roi_lo"] <= r["roi"] <= r["roi_hi"]


def test_the_matches_payload_writes_it_at_the_top_level():
    src = (ROOT / "soccer" / "engine" / "soccer_predict.py").read_text()
    matches = src[src.index('sx.write("matches", {'):src.index('sx.write("tables"')]
    assert '"upset_record": sx.upset_record(),' in matches
