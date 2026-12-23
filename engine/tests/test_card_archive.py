"""Past UFC cards keep their full predictions (card_archive.py)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import card_archive as ca  # noqa: E402


def _card(date, name, fights=1):
    return {"event": {"date": date, "name": name}, "fights": [{"red": f"R{i}", "blue": f"B{i}", "win_prob": 0.6}
                                                             for i in range(fights)], "skipped": [],
            "generated": f"{date}T12:00:00Z"}


def test_a_card_is_archived_whole_when_another_event_replaces_it(tmp_path):
    live = tmp_path / "card.json"
    old = _card("2026-12-12", "UFC 335: Oliveira vs. Lopes", 3)
    live.write_text(json.dumps(old))
    out = tmp_path / "cards"
    assert ca.roll(live, _card("2026-12-12", "UFC 335: Oliveira vs. Lopes"), out) is None
    path = ca.roll(live, _card("2026-12-19", "UFC Fight Night: X vs. Y"), out)
    assert path.name == "2026-12-12-ufc-335-oliveira-vs-lopes.json"
    assert json.loads(path.read_text()) == old
    idx = json.loads((out / "index.json").read_text())["cards"]
    assert idx == [{"key": path.stem, "file": f"cards/{path.name}", "date": "2026-12-12",
                    "name": "UFC 335: Oliveira vs. Lopes", "fights": 3, "skipped": 0,
                    "generated": "2026-12-12T12:00:00Z"}]


def test_an_empty_or_unreadable_card_is_not_archived(tmp_path):
    live = tmp_path / "card.json"
    live.write_text(json.dumps({"event": {"date": "2026-12-12", "name": "A"}, "fights": [], "skipped": []}))
    assert ca.roll(live, _card("2026-12-19", "B"), tmp_path / "cards") is None
    live.write_text("not json")
    assert ca.roll(live, _card("2026-12-19", "B"), tmp_path / "cards") is None
    assert ca.roll(tmp_path / "missing.json", _card("2026-12-19", "B"), tmp_path / "cards") is None


def test_the_index_is_newest_first(tmp_path):
    for d, n in (("2026-10-03", "UFC 332"), ("2026-11-21", "Fight Night"), ("2026-06-20", "Kape")):
        ca.write(_card(d, n), tmp_path)
    assert [r["date"] for r in ca.write_index(tmp_path)] == ["2026-11-21", "2026-10-03", "2026-06-20"]
