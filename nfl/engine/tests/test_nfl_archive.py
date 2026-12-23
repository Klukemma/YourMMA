"""Past weeks keep their full cards (nfl_archive.py)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nfl_archive as na  # noqa: E402
import nfl_export as nx  # noqa: E402


def _games(rows):
    g = pd.DataFrame(rows, columns=["game_id", "home_score", "away_score"])
    g["played"] = g["home_score"].notna() & g["away_score"].notna()
    return g


def _week(week, games):
    return {"season": 2026, "week": week, "game_type": "REG", "label": f"Week {week}",
            "games": games, "generated": "2026-12-20T00:00:00Z"}


def test_a_week_is_archived_when_another_replaces_it_with_its_finals_filled(tmp_path):
    current = tmp_path / "week.json"
    current.write_text(json.dumps(_week(15, [
        {"game_id": "a", "status": "final", "score": {"home": 20, "away": 17}, "pick": "X", "home_td": [{"name": "P"}]},
        {"game_id": "b", "status": "upcoming", "pick": "Y", "home_prob": 0.6}])))
    games = _games([["a", 20, 17], ["b", 31, 10], ["c", None, None]])
    out = tmp_path / "weeks"
    # The same week again: nothing archived.
    assert na.roll(current, {"season": 2026, "week": 15, "game_type": "REG"}, games, out) is None
    path = na.roll(current, {"season": 2026, "week": 16, "game_type": "REG"}, games, out)
    assert path.name == "2026-REG-15.json"
    got = json.loads(path.read_text())
    b = got["games"][1]
    assert b["status"] == "final" and b["score"] == {"home": 31, "away": 10}
    # Everything else exactly as the app had it.
    assert b["pick"] == "Y" and b["home_prob"] == 0.6 and got["games"][0]["home_td"] == [{"name": "P"}]


def test_refresh_fills_late_finals_only_and_writes_the_index(tmp_path):
    out = tmp_path / "weeks"
    na.write(_week(14, [{"game_id": "a", "status": "upcoming", "pick": "X"}]), _games([["a", None, None]]), out)
    assert na.refresh(_games([["a", None, None]]), out) == []
    assert na.refresh(_games([["a", 24, 27]]), out) == ["2026-REG-14.json"]
    g = json.loads((out / "2026-REG-14.json").read_text())["games"][0]
    assert g["score"] == {"home": 24, "away": 27} and g["status"] == "final" and g["pick"] == "X"
    idx = json.loads((out / "index.json").read_text())["weeks"]
    assert idx == [{"key": "2026-REG-14", "file": "weeks/2026-REG-14.json", "season": 2026, "week": 14,
                    "game_type": "REG", "label": "Week 14", "games": 1, "generated": "2026-12-20T00:00:00Z"}]


def test_history_names_each_archived_week():
    log = {"picks": {"g1": {"season": 2026, "week": 15, "game_type": "REG", "game_id": "g1", "kickoff": "x",
                            "home": "A", "away": "B"}}}
    h = nx.history_payload(log, nx.TEAM_SPLIT, archive_dir=na.WEEKS)
    assert h["weeks"][0]["archive"] == "weeks/2026-REG-15.json"
    assert "archive" not in nx.history_payload(log, nx.TEAM_SPLIT)["weeks"][0]


def test_the_shipped_archives_are_complete_and_final():
    idx = json.loads((na.WEEKS / "index.json").read_text())["weeks"]
    assert idx and [r["key"] for r in idx] == sorted((r["key"] for r in idx), reverse=True)
    for r in idx:
        p = json.loads((nx.APP_DATA / r["file"]).read_text())
        assert len(p["games"]) == r["games"] > 0
        assert all(g.get("away") and g.get("home") for g in p["games"])
