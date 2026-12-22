"""F1-14's probe: on the dispatcher's runs, ESPN's quarterbacks for each game
about to start - only names kept - and a report against who started."""
import json

import pandas as pd

import probe_qb as pq

GAMES = pd.DataFrame({"game_id": ["2026_16_HOU_PHI", "2026_16_GB_CHI"], "season": [2026, 2026],
                      "away": ["HOU", "GB"], "home": ["PHI", "CHI"],
                      "kickoff": pd.to_datetime(["2026-12-25 01:15", "2026-12-25 18:00"]),
                      "played": [False, False], "home_qb": ["Jalen Hurts", "Caleb Williams"],
                      "away_qb": ["C.J. Stroud", "Jordan Love"]})
NOW = pd.Timestamp("2026-12-24 23:55")            # 80 minutes before HOU @ PHI


def _fake(url):
    if "scoreboard" in url:
        return 200, {"events": [{"id": "401", "competitions": [{"competitors": [
            {"homeAway": "home", "team": {"abbreviation": "PHI", "id": "21"}},
            {"homeAway": "away", "team": {"abbreviation": "HOU", "id": "34"}}]}]}]}
    if "summary" in url:
        return 200, {"rosters": [{"roster": [{"athlete": {"displayName": "Jalen Hurts", "id": "1"},
                                              "position": {"abbreviation": "QB"}, "starter": True},
                                             {"athlete": {"displayName": "A. Receiver", "id": "2"},
                                              "position": {"abbreviation": "WR"}, "starter": True}]}]}
    if "/teams/21/" in url:
        return 200, {"depthchart": [{"positions": {"qb": {"athletes": [
            {"slot": 2, "displayName": "Tanner McKee"}, {"slot": 1, "displayName": "Jalen Hurts"}]}}}]}
    return 404, None


def test_only_names_are_kept_for_the_games_about_to_start(tmp_path):
    assert pq.probe(GAMES, NOW, fetch=_fake, out_dir=tmp_path, log=lambda *_: None) == 1
    line = json.loads((tmp_path / "2026.jsonl").read_text())
    assert line["game_id"] == "2026_16_HOU_PHI" and line["minutes_before"] == 80
    assert line["summary_qbs"] == [{"name": "Jalen Hurts", "id": "1", "starter": True, "path": "/rosters[0]/roster[0]"}]
    assert line["home_depth_qb1"]["name"] == "Jalen Hurts" and line["away_depth_qb1"] is None
    assert line["away_depth_status"] == 404
    # Outside the probe's two weeks, or with nothing about to start: no call.
    assert pq.probe(GAMES, pd.Timestamp("2027-02-01"), fetch=_fake, out_dir=tmp_path, log=lambda *_: None) == 0
    assert pq.probe(GAMES, pd.Timestamp("2026-12-24 12:00"), fetch=_fake, out_dir=tmp_path,
                    log=lambda *_: None) == 0
    # A failure is a log line, never a stop.
    said = []
    assert pq.probe(GAMES, NOW, fetch=lambda u: 1 / 0, out_dir=tmp_path, log=said.append) == 0 and said


def test_the_report_counts_who_named_the_starter_before_kickoff(tmp_path):
    pq.probe(GAMES, NOW, fetch=_fake, out_dir=tmp_path, log=lambda *_: None)
    played = GAMES.assign(played=True)
    r = pq.report(played, out_dir=tmp_path)
    assert r["team_games"] == 2
    assert r["depth_chart"] == {"named": 1, "of": 2, "right": 1, "share_of_all": 0.5}
    assert r["summary"]["right"] == 1 and r["wire_the_flag"] is False
    assert json.loads((tmp_path / "report.json").read_text())["decide_share"] == 0.9
