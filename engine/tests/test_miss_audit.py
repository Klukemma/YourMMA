"""G1-09: the data-quality audit's shared counting (shared/pick_audit.py)
and the UFC checks (engine/ufc_miss_audit.py)."""
import copy
import math
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(ROOT / "engine"))
import pick_audit  # noqa: E402
import ufc_miss_audit as ma  # noqa: E402


def test_every_pick_is_counted_flags_are_split_by_misses_and_hits_and_the_worst_misses_lead():
    rows = [{"id": "x", "loss": 2.0, "missed": True, "flags": [{"check": "a", "source": "f row 1"}]},
            {"id": "y", "loss": 0.1, "missed": False, "flags": [{"check": "a", "source": "f row 2"}]},
            {"id": "z", "loss": 1.0, "missed": True, "flags": [], "unchecked": ["a"]},
            {"id": "w", "loss": 3.0, "missed": True, "flags": []}]
    out = pick_audit.summary(rows, {"a": "check a"}, k=2)
    a = out["checks"]["a"]
    assert (out["graded"], out["misses"], a["checked"], a["flagged"], a["not_checked"]) == (4, 3, 3, 2, 1)
    assert a["misses"] == {"checked": 2, "flagged": 1, "share": 0.5} and a["hits"]["share"] == 1.0
    assert [w["id"] for w in out["worst"]] == ["w", "x"]
    assert [f["id"] for f in out["flagged_picks"]] == ["x", "y"]
    assert "never voids" in out["rule"]


def _pred(red, blue, winner, prob, status, **kw):
    return dict({"fight_id": f"2026-12-12_{red}_{blue}", "event_name": "UFC 999", "event_date": "2026-12-12",
                 "first_start": "2026-12-12T22:00:00Z", "red_corner": red, "blue_corner": blue,
                 "predicted_winner": winner, "win_probability": prob, "status": status,
                 "timestamp": "2026-12-12T10:00:00", "actual_winner": winner if status == "correct" else "other"}, **kw)


def test_ufc_checks_a_replacement_and_a_stale_price_on_every_graded_bout(tmp_path):
    history = {"predictions": [
        _pred("Ann Able", "Bea Bold", "Ann Able", 0.7, "incorrect", market_fetched_at="2026-12-08T10:00:00Z"),
        _pred("Cat Cole", "Dee Dunn", "Cat Cole", 0.6, "correct", market_fetched_at="2026-12-12T12:00:00Z"),
        _pred("Eve East", "Fay Fern", "Eve East", 0.55, "correct"),
        _pred("Gil Gray", "Hal Hart", "Gil Gray", 0.5, "pending")]}
    from name_resolution import norm_name
    changes = [(norm_name("Bea Bold"), datetime(2026, 12, 12), 7, "UFC 999", "Old")]
    before = copy.deepcopy(history)
    out = ma.audit(history, path=tmp_path / "miss_audit.json", change_rows=changes)
    assert history == before
    assert out["graded"] == 3 and out["misses"] == 1
    c = out["checks"]
    assert (c["bout_changed"]["flagged"], c["stale_price"]["flagged"], c["stale_price"]["checked"]) == (1, 1, 2)
    worst = out["worst"][0]
    assert worst["loss"] == pytest.approx(-math.log(0.3))
    flags = {f["check"]: f for f in worst["flags"]}
    assert flags["bout_changed"]["source"] == "engine/data/fight_changes.csv line 7"
    assert flags["stale_price"]["age_h"] == pytest.approx(108)
