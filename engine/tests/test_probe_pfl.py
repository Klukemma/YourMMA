import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probe_pfl as pp  # noqa: E402

LIST = """== Scheduled events ==
{| class="wikitable"
| [[PFL World Tournament 1 (2027)|PFL 1]] || March 1, 2027
|}
== Past events ==
| [[PFL 2026 Championship]] || Nov 2026
"""
EVENT = """== Fight card ==
{{MMAevent bout|Lightweight|Alpha One|vs.|Bravo Two| | | |}}
{{MMAevent bout|Welterweight|Charlie Three|def.|Delta Four|KO|1|1:00}}
"""


def test_the_probe_saves_each_page_and_counts_the_bouts_not_yet_fought(tmp_path):
    def fetch(titles):
        out = {}
        for t in titles:
            if t == pp.LIST:
                out[t] = LIST
            elif t.startswith("PFL World Tournament 1"):
                out[t] = EVENT
        return out
    r = pp.probe(fetch, datetime(2026, 12, 22, tzinfo=timezone.utc), tmp_path, log=lambda *_: None)
    assert r["scheduled_links"] == ["PFL World Tournament 1 (2027)"]
    assert r["pages"]["PFL World Tournament 1 (2027)"]["scheduled_bouts"] == 1
    assert r["pages"]["PFL World Tournament 1 (2027)"]["bout_templates"] == 2
    assert "2027 in Professional Fighters League" in r["missing"]
    assert (tmp_path / "pfl_world_tournament_1_2027.txt").read_text() == EVENT
    assert json.loads((tmp_path / "report.json").read_text())["errors"] == []


def test_a_failed_fetch_is_written_never_raised(tmp_path):
    def fetch(titles):
        raise OSError("no route")
    r = pp.probe(fetch, datetime(2026, 12, 22, tzinfo=timezone.utc), tmp_path, log=lambda *_: None)
    assert r["errors"] and r["pages"] == {}
