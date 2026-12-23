"""The snapshot and its loaders: franchise codes, kickoffs, line convention."""

import pandas as pd
import pytest

import nfl_data as nd


def test_moved_franchises_keep_one_history():
    assert nd.franchise("OAK") == "LV" and nd.franchise("SD") == "LAC" and nd.franchise("STL") == "LA"
    assert nd.franchise("KC") == "KC"


def test_home_city_follows_the_code_the_season_used():
    # The Rams were in St. Louis (Central) before 2016 and are in Los Angeles now.
    assert nd.home_offset("STL") == -6 and nd.home_offset("LA") == -8


@pytest.mark.parametrize("day,clock,utc", [
    ("2026-10-18", "13:00", "2026-10-18 17:00"),   # daylight saving: UTC-4
    ("2026-11-08", "13:00", "2026-11-08 18:00"),   # standard time: UTC-5
    ("2026-10-18", "09:30", "2026-10-18 13:30"),   # a London morning kickoff
    ("2026-10-18", None, "2026-10-18 17:00"),      # no time posted yet
])
def test_kickoffs_are_utc(day, clock, utc):
    assert nd.kickoff_utc(day, clock) == pd.Timestamp(utc)


def test_games_load_in_kickoff_order_with_known_teams(games):
    assert games["kickoff"].is_monotonic_increasing
    assert set(games["home"]) | set(games["away"]) <= set(nd.TEAMS)
    assert len(nd.TEAMS) == 32
    assert games["season"].min() == nd.FIRST_SEASON


def test_spread_line_is_the_home_sides_expected_margin(games):
    played = games[games["played"] & games["spread_line"].notna()]
    # Favourites win far more often than not: the sign convention is right.
    agree = ((played["spread_line"] > 0) == (played["result"] > 0))[played["spread_line"] != 0]
    assert agree.mean() > 0.6


def test_played_means_both_scores(games):
    played = games[games["played"]]
    assert played["home_score"].notna().all() and played["away_score"].notna().all()
    assert (played["result"] == played["home_score"] - played["away_score"]).all()


@pytest.mark.snapshot
def test_every_completed_game_has_team_stats(games, team_games):
    """nflverse posts results within hours and statistics overnight, so the
    last few days' finals may have none yet; anything older must."""
    have = team_games.groupby("game_id").size()
    cutoff = games["kickoff"][games["played"]].max() - pd.Timedelta(days=3)
    done = games[games["played"] & (games["season"] >= 2000) & (games["kickoff"] < cutoff)]
    missing = done[~done["game_id"].isin(have.index)]
    assert len(missing) <= 5, missing["game_id"].tolist()


def test_team_stat_rows_are_offense(team_games):
    sample = team_games.dropna(subset=["plays"])
    assert (sample["plays"] >= 0).all()
    assert sample["plays"].median() > 50


def test_a_missing_statistics_file_keeps_the_rest_of_the_sync(monkeypatch, tmp_path):
    """Week 1: the schedule and the injury report exist, the season's
    statistics do not yet. The injuries must still arrive and the
    statistics on file must survive."""
    import io
    for name in ("GAMES", "TEAM_GAMES", "QB_GAMES", "INJURIES"):
        monkeypatch.setattr(nd, name, tmp_path / f"{name.lower()}.csv.gz")
    old_team = pd.DataFrame({"season": [2025], "week": [1], "game_id": ["g"], "team": ["KC"]})
    nd._write(old_team, nd.TEAM_GAMES)
    games_csv = ("game_id,season,week,gameday,gametime,home_team,away_team,home_score,away_score,spread_line\n"
                 "2026_01_KC_BUF,2026,1,2026-09-13,13:00,BUF,KC,,,3\n")
    injuries_csv = "season,game_type,team,week,gsis_id,position,full_name,report_primary_injury,report_status,practice_status\n2026,REG,BUF,1,x,QB,Q B,Ankle,Out,DNP\n"

    def fake_read(url, **kw):
        if url == nd.GAMES_URL:
            return pd.read_csv(io.StringIO(games_csv))
        if "injuries" in url:
            return pd.read_csv(io.StringIO(injuries_csv))
        raise OSError("404 Not Found")
    monkeypatch.setattr(nd, "_read", fake_read)
    lines = []
    result = nd.sync(seasons=[2026], log=lines.append)
    assert result["fetched"]["injuries"] == [2026] and result["fetched"]["team"] == []
    assert len(nd.load_injuries(nd.INJURIES)) == 1
    assert pd.read_csv(nd.TEAM_GAMES)["season"].tolist() == [2025]
    assert any("keeping what is on file" in l for l in lines)


def test_injury_reports_keep_every_season_and_sync_injuries_touches_nothing_else(monkeypatch, tmp_path):
    """Past seasons' reports stay on file (the vacated-usage test reads
    them), sync_injuries merges season by season, and a season it cannot
    fetch keeps its rows."""
    import io
    monkeypatch.setattr(nd, "INJURIES", tmp_path / "injuries.csv.gz")
    monkeypatch.setattr(nd, "TEAM_GAMES", tmp_path / "team_games.csv.gz")
    head = "season,game_type,team,week,gsis_id,position,full_name,report_primary_injury,report_status,practice_status\n"
    nd._write(pd.read_csv(io.StringIO(head + "2010,REG,BUF,3,old,WR,Old Row,Knee,Out,DNP\n"
                                      "2011,REG,KC,2,keep,RB,Keep Me,Ankle,Out,DNP\n")), nd.INJURIES)

    def fake_read(url, **kw):
        if "injuries_2010" in url:
            return pd.read_csv(io.StringIO(head + "2010,REG,BUF,3,new,WR,New Row,Knee,Doubtful,LP\n"))
        if "injuries_2012" in url:
            return pd.read_csv(io.StringIO(head + "2012,REG,NE,1,n,TE,N E,Hand,Out,DNP\n"))
        raise OSError("404 Not Found")
    monkeypatch.setattr(nd, "_read", fake_read)
    out = nd.sync_injuries(seasons=[2010, 2011, 2012], log=lambda *_: None)
    assert out["fetched"] == [2010, 2012]
    inj = nd.load_injuries(nd.INJURIES)
    assert sorted(inj["full_name"]) == ["Keep Me", "N E", "New Row"]
    assert not nd.TEAM_GAMES.exists()


def test_sync_extra_writes_only_its_own_files_and_keeps_a_season_it_cannot_fetch(monkeypatch, tmp_path):
    """The props files (B1-07, B1-16, B1-20, A1-13) live in files of their
    own: sync_extra writes them and nothing else, records the columns each
    source had, and a source that fails keeps what is on file."""
    import io
    import json
    for name in ("PLAYER_AIR", "DRAFT", "DEF_SNAPS", "ROSTER_HISTORY", "EXTRA_COLUMNS", "GAMES",
                 "PLAYER_GAMES", "SNAPS", "PLAYER_IDS", "INJURIES"):
        monkeypatch.setattr(nd, name, tmp_path / f"{name.lower()}.csv.gz")
    nd._write(pd.DataFrame({"season": [2013], "week": [1], "game_id": ["old"], "team": ["KC"],
                            "player": ["Kept"], "defense_snaps": [50]}), nd.DEF_SNAPS)
    stats = ("player_id,player_display_name,position,season,week,game_id,team,receiving_air_yards,"
             "receiving_yards_after_catch,passing_air_yards,passing_yards_after_catch,targets\n"
             "a,A,WR,{s},1,g{s},OAK,55,12,0,0,6\nb,B,LB,{s},1,g{s},OAK,0,0,0,0,0\n")
    snaps = ("game_id,season,game_type,week,player,pfr_player_id,position,team,offense_snaps,offense_pct,"
             "defense_snaps,defense_pct,st_snaps,st_pct\n"
             "g{s},{s},REG,1,D,d1,CB,KC,0,0,60,0.9,3,0.1\ng{s},{s},REG,1,O,o1,WR,KC,50,0.8,0,0,2,0.1\n")
    roster = ("season,week,game_type,team,gsis_id,full_name,position,status,status_description_abbr\n"
              "{s},1,REG,KC,a,A,WR,RES,R01\n{s},1,REG,KC,c,C,CB,ACT,A01\n")
    players = ("gsis_id,pfr_id,display_name,position,draft_year,draft_round,draft_pick,draft_team,rookie_season\n"
               "a,pa,A,WR,2012,1,7,KC,2012\n")

    def fake_read(url, **kw):
        s = next((y for y in (2012, 2013, 2014) if str(y) in url), None)
        if "snap_counts_2013" in url:
            raise OSError("404 Not Found")
        if "stats_player_week" in url:
            return pd.read_csv(io.StringIO(stats.format(s=s)))
        if "snap_counts" in url:
            return pd.read_csv(io.StringIO(snaps.format(s=s)))
        if "roster_weekly" in url:
            return pd.read_csv(io.StringIO(roster.format(s=s)))
        if "players.csv" in url:
            return pd.read_csv(io.StringIO(players))
        raise AssertionError(f"sync_extra must not fetch {url}")
    monkeypatch.setattr(nd, "_read", fake_read)
    out = nd.sync_extra(seasons=[2012, 2013, 2014], log=lambda *_: None)
    assert out["fetched"]["air"] == [2012, 2013, 2014] and out["fetched"]["def"] == [2014]
    assert out["fetched"]["roster"] == [2012, 2013, 2014]
    air = nd.load_player_air(nd.PLAYER_AIR)
    assert set(air["player_id"]) == {"a"} and set(air["team"]) == {"LV"}
    assert air["receiving_air_yards"].tolist() == [55, 55, 55]
    d = nd.load_def_snaps(nd.DEF_SNAPS)
    assert sorted(d["player"]) == ["D", "Kept"]            # 2013 kept as it was; the WR left out
    r = nd.load_roster_history(nd.ROSTER_HISTORY)
    assert set(r["gsis_id"]) == {"a"} and set(r["status"]) == {"RES"}
    assert nd.load_draft(nd.DRAFT)["draft_round"].tolist() == [1]
    cols = json.loads(nd.EXTRA_COLUMNS.read_text())
    assert "draft_round" in cols["players"] and "st_snaps" in cols["snap_counts"]
    for name in ("GAMES", "PLAYER_GAMES", "SNAPS", "PLAYER_IDS", "INJURIES"):
        assert not getattr(nd, name).exists()
