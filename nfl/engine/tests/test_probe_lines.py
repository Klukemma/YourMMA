"""A1-02's probe: reads a past-lines spreadsheet in memory and keeps only
coverage and close agreement (no raw file)."""
import json

import pandas as pd

import probe_lines as pl


ROWS = [["Data from a site, see terms"], [],
        ["Date", "Home Team", "Away Team", "Home Odds Open", "Home Odds Close", "Away Odds Open", "Away Odds Close"],
        [pd.Timestamp("2016-09-11"), "Kansas City Chiefs", "San Diego Chargers", 1.4, 1.35, 3.1, 3.3],
        [pd.Timestamp("2016-09-12"), "St. Louis Rams", "Oakland Raiders", 2.0, None, 1.9, None]]
SHEET = b"the spreadsheet's bytes"


def _read_excel(body, header=None):
    """What pandas reads from the sheet (openpyxl is installed by the probe
    step only, so the suite does not need it): the rows as they stand."""
    assert body.read() == SHEET and header is None
    return pd.DataFrame(ROWS)


def test_the_sheet_is_matched_to_nflverse_and_only_a_summary_is_kept(monkeypatch, tmp_path):
    page = ('<p>Data is free to download for personal use only. Commercial use needs permission.</p>'
            '<a href="/files/nfl.xlsx">NFL</a>').encode()
    monkeypatch.setattr(pl.pd, "read_excel", _read_excel)
    answers = {pl.ASB_PAGE: (200, page), "https://www.aussportsbetting.com/files/nfl.xlsx": (200, SHEET)}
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
