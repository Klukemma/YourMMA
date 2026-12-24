"""nfl_trends.py: each team's record against the closing spread and total,
and who scored the first touchdown, from games played before the run."""

import pandas as pd

import nfl_trends as tr


def _games():
    rows = [
        # KC -6.5 at home, wins by 7: covers; 41 under a 44.5 total; KC scores first.
        dict(game_id="g1", season=2026, week=1, game_type="REG", kickoff="2026-09-10 00:20", home="KC", away="LV",
             home_score=24, away_score=17, spread_line=6.5, total_line=44.5, played=True),
        # KC +3 away at DEN, loses by 3: a push; 51 over a 43 total; DEN (home) first.
        dict(game_id="g2", season=2026, week=2, game_type="REG", kickoff="2026-09-17 20:25", home="DEN", away="KC",
             home_score=27, away_score=24, spread_line=3.0, total_line=43.0, played=True),
        # No closing line on file: counted as played, out of the spread and total records.
        dict(game_id="g3", season=2026, week=3, game_type="REG", kickoff="2026-09-24 17:00", home="KC", away="DEN",
             home_score=10, away_score=20, spread_line=None, total_line=None, played=True),
        # After the run: left out.
        dict(game_id="g4", season=2026, week=4, game_type="REG", kickoff="2026-10-01 17:00", home="LV", away="KC",
             home_score=30, away_score=0, spread_line=1.0, total_line=40.0, played=True),
        # Last season: left out.
        dict(game_id="g0", season=2025, week=18, game_type="REG", kickoff="2026-01-04 17:00", home="KC", away="LV",
             home_score=3, away_score=40, spread_line=7.0, total_line=40.0, played=True),
    ]
    g = pd.DataFrame(rows)
    g["kickoff"] = pd.to_datetime(g["kickoff"])
    return g


NOW = pd.Timestamp("2026-09-30T00:00:00Z")
SIDES = {"g1": "home", "g2": "home"}       # g3's first touchdown is not on file yet


def test_a_teams_record_is_from_its_own_side_of_each_line_before_the_run():
    kc = tr.team_trends(_games(), 2026, NOW, SIDES)["KC"]
    assert kc["games"] == 3
    assert kc["ats"]["record"] == [1, 0, 1] and kc["ats"]["home"] == [1, 0, 0] and kc["ats"]["away"] == [0, 0, 1]
    assert kc["ats"]["fav"] == [1, 0, 0] and kc["ats"]["dog"] == [0, 0, 1] and kc["ats"]["no_line"] == 1
    assert kc["ats"]["avg_by"] == 0.25                  # +0.5 and 0.0
    assert kc["ou"]["record"] == [1, 1, 0] and kc["ou"]["no_line"] == 1
    assert kc["first_td"] == {"us": 1, "them": 1, "none": 0, "not_on_file": 1, "recent": [None, "them", "us"]}
    assert kc["ats"]["recent"] == [None, "P", "W"]       # newest first
    assert [r["week"] for r in kc["log"]] == [3, 2, 1]
    g2 = kc["log"][1]
    assert (g2["opp"], g2["home"], g2["score"], g2["line"], g2["cover"], g2["ou"]) == ("DEN", False, [24, 27], -3.0, "P", "O")
    den = tr.team_trends(_games(), 2026, NOW, SIDES)["DEN"]
    assert den["ats"]["record"] == [0, 0, 1] and den["first_td"]["us"] == 1


def test_the_leagues_rates_count_each_game_once():
    lg = tr.league_trends(_games(), 2026, NOW, SIDES)
    assert lg == {"games": 3, "home_ats": [1, 0, 1], "fav_ats": [1, 0, 1], "ou": [1, 1, 0], "home_first_td": [2, 0, 0]}


def test_the_markdown_page_lists_every_team_and_game_with_the_caveat():
    t = tr.payload(_games(), 2026, NOW, SIDES)
    md = tr.markdown(t, "2026-09-30T00:00:00Z")
    assert "already in the price of its next game" in md
    assert "| KC | 3 | 1-0-1 (100%) |" in md
    assert "| 2 | @ DEN | 24-27 | +3 | P | 51 (43) | O | allowed first |" in md
    assert "| 3 | vs DEN | 10-20 | - | - | - | - | not on file |" in md
    assert "- Home side scored the first touchdown: 2 of 2 (100%)" in md
