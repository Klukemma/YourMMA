"""A1-02's probe: reads a past-lines spreadsheet in memory and keeps only
coverage and close agreement (no raw file)."""
import io
import json

import pandas as pd

import probe_lines as pl


def _sheet():
    rows = [["Data from a site, see terms"], [],
            ["Date", "Home Team", "Away Team", "Home Odds Open", "Home Odds Close", "Away Odds Open", "Away Odds Close"],
            [pd.Timestamp("2016-09-11"), "Kansas City Chiefs", "San Diego Chargers", 1.4, 1.35, 3.1, 3.3],
            [pd.Timestamp("2016-09-12"), "St. Louis Rams", "Oakland Raiders", 2.0, None, 1.9, None]]
    buf = io.BytesIO()
    pd.DataFrame(rows).to_excel(buf, header=False, index=False)
    return buf.getvalue()


def test_the_sheet_is_matched_to_nflverse_and_only_a_summary_is_kept(monkeypatch, tmp_path):
    page = ('<p>Data is free to download for personal use only. Commercial use needs permission.</p>'
            '<a href="/files/nfl.xlsx">NFL</a>').encode()
    answers = {pl.ASB_PAGE: (200, page), "https://www.aussportsbetting.com/files/nfl.xlsx": (200, _sheet())}
    monkeypatch.setattr(pl, "get", lambda url: answers.get(url, (404, b"")))
    games = pd.DataFrame({"season": [2016, 2016], "game_type": ["REG", "REG"], "game_id": ["a", "b"],
                          "gameday": ["2016-09-11", "2016-09-13"], "home_team": ["KC", "LA"], "away_team": ["LAC", "LV"],
                          "close_nflverse": [pl.novig_decimal(1.35, 3.3) + 0.004, 0.5]})
    report = {}
    pl.probe_asb(games, report)
    e = report["aussportsbetting"]
    assert any("personal use" in t for t in e["terms"]) and e["unknown_names"] == []
    s = e["by_season"]["2016"]
    # Game b is dated a day after the sheet's row (matched on the day before) and has no close.
    assert s == {"games": 2, "open_and_close": 1, "share": 0.5, "close_gap_median": 0.004, "close_gap_n": 1}
    assert "raw" not in json.dumps(report)
