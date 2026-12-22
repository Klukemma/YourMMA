"""The PFL card (P1-02): events from the saved Wikipedia pages, the
append-only refresh of PFL results, and the predicted card."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pfl_card as pc  # noqa: E402

F = Path(__file__).resolve().parent / "fixtures" / "wiki" / "pfl"
SEASON_2026 = (F / "2026_in_professional_fighters_league.txt").read_text()
LIST = (F / "list_of_pfl_events.txt").read_text()
UPCOMING = """{{Infobox MMA event|name=PFL Test Night|date={{Start date|2027|3|6}}}}
==Fight card==
{{MMAevent bout|Heavyweight|Fighter One|vs.|Fighter Two| | | |}}
{{MMAevent bout|Lightweight|Somebody New|vs.|Fighter Three| | | |}}
{{MMAevent bout|Lightweight|Done Already|def.|Fighter Four|KO|1|1:00}}
"""
SEASON_2027 = """==Events list==
{| class="wikitable"
|-
|1
|[[PFL Test Night]]
|{{dts|2027|Mar|06}}
|[[Some Arena]]
|}
"""


def _pages(extra=None):
    pages = {pc.SEASON.format(2026): SEASON_2026, pc.LIST: LIST}
    pages.update(extra or {})
    return lambda titles: {t: pages[t] for t in titles if t in pages}


def _bouts(path):
    """A small world: a dozen fighters, sixty bouts, one of them PFL."""
    names = ["Fighter One", "Fighter Two", "Fighter Three", "Fighter Four", "Ann Alpha", "Bea Beta",
             "Cy Gamma", "Di Delta", "Ed Eps", "Flo Zeta", "Gus Eta", "Hal Theta"]
    rows = []
    for i in range(60):
        w, l = names[i % 12], names[(i * 5 + 1) % 12]
        if w == l:
            continue
        rows.append({"date": f"2025-{1 + i % 12:02d}-{1 + i % 27:02d}", "event": f"Event {i}",
                     "promotion": pc.PFL if i == 59 else "Other", "weight": "", "winner": w, "loser": l,
                     "result": "win", "method": "KO (punch)" if i % 3 else "Decision", "round": "1",
                     "time": "1:00", "card": "", "source": f"Event {i}"})
    pd.DataFrame(rows).to_csv(path, index=False, compression="gzip")
    return len(rows)


def test_events_come_from_the_tables_once_each_with_sections_for_events_without_an_article():
    ev = pc.all_events({pc.SEASON.format(2026): SEASON_2026, pc.LIST: LIST})
    by = {e["name"]: e for e in ev}
    mena = by["PFL MENA 12: MMA's Most Wanted"]
    assert str(mena["date"]) == "2026-12-11" and mena["section"] == "PFL MENA 12: MMA's Most Wanted"
    assert str(by["PFL Lyon: Lapilus vs. McKee"]["date"]) == "2026-12-19"
    # The two pages date Chicago a day apart: one event, not two.
    assert sum(1 for e in ev if e["name"].startswith("PFL Chicago: Carmouche vs. Bishop 2")) == 1
    assert all("PFL" in e["name"] or "Professional" in e["name"] for e in ev)


def test_only_bouts_not_yet_fought_are_on_the_card():
    assert pc.card_bouts(UPCOMING) == [{"weight": "Heavyweight", "a": "Fighter One", "b": "Fighter Two"},
                                       {"weight": "Lightweight", "a": "Somebody New", "b": "Fighter Three"}]


def test_no_event_still_to_come_says_so_and_adds_the_season_pages_new_results(tmp_path):
    path = tmp_path / "world.csv.gz"
    n = _bouts(path)
    out = tmp_path / "pfl.json"
    r = pc.run(datetime(2026, 12, 22, 12, tzinfo=timezone.utc), _pages(), path, out, tmp_path / "none.json",
               log=lambda *_: None)
    assert r["event"] is None and r["bouts"] == []
    assert r["missing_reason"] == "Wikipedia lists no PFL event still to come"
    assert r["last_event"] == {"name": "PFL Lyon: Lapilus vs. McKee", "date": "2026-12-19"}
    # MENA 12 is a section of the season page: its results are added; events
    # with an article the fake cannot fetch add nothing. Nothing is dropped.
    read = {e["event"]: e["bouts"] for e in r["added"]["events_read"]}
    assert read["PFL MENA 12: MMA's Most Wanted"] == 7
    after = pd.read_csv(path)
    assert len(after) == n + r["added"]["bouts"] and r["added"]["bouts"] >= 7
    assert r["record"] == {"missing_reason": "the PFL test (P1-01) has no result file"}
    assert json.loads(out.read_text())["missing_reason"] == r["missing_reason"]
    # A second run adds nothing more.
    r2 = pc.run(datetime(2026, 12, 22, 12, tzinfo=timezone.utc), _pages(), path, out, tmp_path / "none.json",
                log=lambda *_: None)
    assert r2["added"]["bouts"] == 0 and len(pd.read_csv(path)) == len(after)


def test_the_next_card_is_predicted_with_the_passed_tests_record(tmp_path):
    path = tmp_path / "world.csv.gz"
    _bouts(path)
    test = tmp_path / "pfl_results_test.json"
    test.write_text(json.dumps({"verdict": "PASS", "bouts": 969, "events": 93, "accuracy_model": 0.64,
                                "log_loss_model": 0.6397, "log_loss_coin": 0.6931, "mean_d": -0.053,
                                "lo": -0.074, "hi": -0.033, "plan_registered_at": "x",
                                "last_pfl_bout_on_file": "2026-08-22", "judged": ["2021-01-01", "2026-12-22"],
                                "picks_65": {"bouts": 313, "won": 0.73}}))
    fetch = _pages({pc.SEASON.format(2027): SEASON_2027, "PFL Test Night": UPCOMING})
    r = pc.run(datetime(2027, 2, 1, tzinfo=timezone.utc), fetch, path, tmp_path / "pfl.json", test,
               log=lambda *_: None)
    assert r["event"]["name"] == "PFL Test Night" and r["event"]["date"] == "2027-03-06"
    assert [(b["a"]["name"], b["b"]["name"]) for b in r["bouts"]] == [("Fighter One", "Fighter Two"),
                                                                     ("Somebody New", "Fighter Three")]
    assert all(0 < b["p_a"] < 1 and b["pick"] in (b["a"]["name"], b["b"]["name"]) for b in r["bouts"])
    assert r["bouts"][1]["a"] == {"name": "Somebody New", "bouts": 0, "new": True}
    assert r["chances_shown"] is True
    s = r["record"]["sentence"]
    assert s.startswith("On 969 PFL bouts from 2021-2026") and "64%" in s and "never measured against betting prices" in s


def test_a_failed_test_hides_every_chance(tmp_path):
    path = tmp_path / "world.csv.gz"
    _bouts(path)
    test = tmp_path / "t.json"
    test.write_text(json.dumps({"verdict": "FAIL", "bouts": 969, "judged": ["2021-01-01", "2026-12-22"],
                                "last_pfl_bout_on_file": "2026-08-22"}))
    fetch = _pages({pc.SEASON.format(2027): SEASON_2027, "PFL Test Night": UPCOMING})
    r = pc.run(datetime(2027, 2, 1, tzinfo=timezone.utc), fetch, path, tmp_path / "pfl.json", test,
               log=lambda *_: None)
    assert r["chances_shown"] is False and all(b["p_a"] is None and b["pick"] is None for b in r["bouts"])
    assert "did not beat a coin" in r["record"]["sentence"]


def test_the_shipped_sentence_is_built_from_the_registered_result():
    rec = pc.record_of()
    r = json.loads(pc.TEST.read_text())
    assert rec["verdict"] == r["verdict"]
    assert f"{r['accuracy_model']:.0%}" in rec["sentence"]
    assert rec["picks_65"]["at_least"] == pc.PICKS_AT
    assert all(c["bouts"] >= pc.OVER_MIN_BOUTS and c["mean_chance"] - c["favourite_won"] >= pc.OVER_GAP
               for c in rec["overconfident"])
