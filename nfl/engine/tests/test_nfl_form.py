"""The record and last five beside each team's name."""

import pandas as pd

import nfl_form as nform


def _games():
    rows = [
        ("2025_20_KC_BUF", 2025, 20, "DIV", "2026-01-18 20:00", "BUF", "KC", 27, 24),
        ("2026_01_KC_LAC", 2026, 1, "REG", "2026-09-10 00:15", "LAC", "KC", 20, 23),
        ("2026_02_BUF_KC", 2026, 2, "REG", "2026-09-20 17:00", "KC", "BUF", 31, 31),
        ("2026_03_KC_DEN", 2026, 3, "REG", "2026-09-27 20:25", "DEN", "KC", 10, 30),
        ("2026_04_LV_KC", 2026, 4, "REG", "2026-10-04 17:00", "KC", "LV", None, None),
    ]
    g = pd.DataFrame(rows, columns=["game_id", "season", "week", "game_type", "kickoff",
                                    "home", "away", "home_score", "away_score"])
    g["kickoff"] = pd.to_datetime(g["kickoff"])
    g["played"] = g["home_score"].notna()
    g["neutral"] = 0
    return g


def test_record_counts_only_this_regular_season_before_the_game():
    f = nform.form(_games(), "KC", pd.Timestamp("2026-10-04 17:00"), 2026)
    assert f["record"] == {"wins": 2, "losses": 0, "ties": 1}
    assert "playoffs" not in f


def test_last_five_newest_first_with_margins_and_reaching_back_a_season():
    f = nform.form(_games(), "KC", pd.Timestamp("2026-10-04 17:00"), 2026)
    assert [b["result"] for b in f["last5"]] == ["W", "T", "W", "L"]
    assert [b["code"] for b in f["last5"]] == ["20", "T", "3", "3"]
    assert f["last5"][0]["score"] == "30-10" and f["last5"][0]["home"] is False


def test_a_game_never_appears_beside_itself():
    kick = pd.Timestamp("2026-09-27 20:25")
    f = nform.form(_games(), "KC", kick, 2026)
    assert all(b["date"] < "2026-09-27" for b in f["last5"])


# ---------------------------------------------------------------- players' last five

def _player_games():
    """KC's schedule across a season turn - a playoff game, a bye in week 3 -
    with GAME the game the lists are for and one played after it."""
    rows = [
        ("2025_18_KC_DEN", 2025, 18, "REG", "2026-01-04 21:25", "DEN", "KC", 20, 17),
        ("2025_19_HOU_KC", 2025, 19, "WC", "2026-01-11 01:00", "KC", "HOU", 24, 10),
        ("2026_01_KC_LAC", 2026, 1, "REG", "2026-09-10 00:15", "LAC", "KC", 20, 23),
        ("2026_02_BUF_KC", 2026, 2, "REG", "2026-09-20 17:00", "KC", "BUF", 31, 31),
        ("2026_04_KC_DEN", 2026, 4, "REG", "2026-10-04 20:25", "DEN", "KC", 10, 30),
        ("2026_05_LV_KC", 2026, 5, "REG", "2026-10-11 17:00", "KC", "LV", 27, 3),     # GAME
        ("2026_06_KC_LV", 2026, 6, "REG", "2026-10-18 20:05", "LV", "KC", 13, 21),
        ("2026_07_KC_NE", 2026, 7, "REG", "2026-10-25 17:00", "NE", "KC", None, None),
    ]
    g = pd.DataFrame(rows, columns=["game_id", "season", "week", "game_type", "kickoff",
                                    "home", "away", "home_score", "away_score"])
    g["kickoff"] = pd.to_datetime(g["kickoff"])
    g["played"] = g["home_score"].notna()
    g["neutral"] = 0
    return g


GAME = pd.Timestamp("2026-10-11 17:00")


def _lines(rows):
    """nfl_td.player_lines-shaped rows: (game_id, gsis_id, team, carries,
    targets, receptions, rushing yards, receiving yards, rushing TDs,
    receiving TDs, has a box-score line)."""
    cols = ["game_id", "gsis_id", "team", "carries", "targets", "receptions", "rushing_yards",
            "receiving_yards", "rushing_tds", "receiving_tds", "has_stats"]
    f = pd.DataFrame(rows, columns=cols)
    f["name"], f["position"], f["offense_pct"], f["in_snaps"] = f["gsis_id"], "RB", 0.5, True
    for c in cols[3:10]:
        f[c] = f[c].astype(float)
    f["tds"] = f["rushing_tds"] + f["receiving_tds"]
    f["scored"] = (f["tds"] >= 1).astype(float)
    return f


def _runner_lines(game5_box=True):
    """kc1 played every game for KC; lac2 played for LAC, then KC."""
    return _lines([
        ("2025_18_KC_DEN", "kc1", "KC", 10, 2, 1, 40, 8, 0, 0, True),
        ("2025_19_HOU_KC", "kc1", "KC", 15, 3, 3, 70, 25, 1, 0, True),
        ("2026_01_KC_LAC", "kc1", "KC", 12, 4, 2, 51, 12, 0, 1, True),
        ("2026_01_KC_LAC", "lac2", "LAC", 0, 6, 5, 0, 61, 0, 0, True),
        ("2026_02_BUF_KC", "kc1", "KC", 18, 1, 0, -3, 0, 0, 0, True),
        ("2026_04_KC_DEN", "kc1", "KC", 20, 5, 4, 88, 30, 2, 0, game5_box),
        ("2026_04_KC_DEN", "lac2", "KC", 0, 3, 2, 0, 19, 0, 0, game5_box),
        ("2026_05_LV_KC", "kc1", "KC", 25, 2, 2, 140, 9, 3, 0, True),     # GAME itself
        ("2026_05_LV_KC", "lac2", "KC", 0, 8, 7, 0, 99, 0, 2, True),
        ("2026_06_KC_LV", "kc1", "KC", 9, 9, 9, 99, 99, 9, 9, True),      # after it
    ])


def test_a_players_last_five_are_his_games_before_kickoff_newest_first():
    h = nform.PlayerHistory(_runner_lines(), _player_games())
    last, reason = h.last("kc1", GAME)
    assert reason is None
    assert [b["date"] for b in last] == ["2026-10-04", "2026-09-20", "2026-09-09", "2026-01-10", "2026-01-04"]
    first = last[0]
    assert first == {"date": "2026-10-04", "season": 2026, "game_type": "REG", "team": "KC",
                     "opponent": "DEN", "home": False, "neutral": False, "carries": 20,
                     "targets": 5, "receptions": 4, "yards": 118, "tds": 2, "scored": True}
    # Last season's playoff game counts; the bye (week 3) is simply not there.
    assert last[3]["game_type"] == "WC" and last[3]["season"] == 2025 and last[3]["home"] is True
    assert last[1]["yards"] == -3 and last[1]["scored"] is False
    assert last[2]["tds"] == 1 and last[2]["scored"] is True     # a receiving TD counts


def test_a_game_on_or_after_kickoff_never_appears_in_a_players_last_five():
    games, lines = _player_games(), _runner_lines()
    h = nform.PlayerHistory(lines, games)
    for pid in ("kc1", "lac2"):
        last, _ = h.last(pid, GAME)
        assert all(b["date"] < "2026-10-11" for b in last)
        assert all(b["carries"] != 25 and b["carries"] != 9 for b in last)
    # Hiding every row from GAME's kickoff on - and scrambling the scores of
    # the games played since - changes nothing.
    kick = games.set_index("game_id")["kickoff"]
    early = lines[lines["game_id"].map(kick) < GAME]
    later = games.copy()
    later.loc[later["kickoff"] >= GAME, ["home_score", "away_score"]] = None
    later["played"] = later["home_score"].notna()
    hidden = nform.PlayerHistory(early, later)
    for pid in ("kc1", "lac2", "nobody"):
        assert hidden.last(pid, GAME) == h.last(pid, GAME)
        assert hidden.missing_box_scores("KC", GAME) == h.missing_box_scores("KC", GAME)
    # A timezone-aware kickoff, as week.json stamps it, is the same instant.
    assert h.last("kc1", "2026-10-11T17:00:00Z") == h.last("kc1", GAME)


def test_fewer_than_five_games_are_listed_as_they_are_and_say_why():
    h = nform.PlayerHistory(_runner_lines(), _player_games())
    last, reason = h.last("lac2", GAME)
    assert len(last) == 2 and reason == "2 NFL games on file"
    # He moved: each game is read from the side he played for then.
    assert [(b["team"], b["opponent"], b["home"]) for b in last] == [("KC", "DEN", False), ("LAC", "KC", True)]
    one, why = h.last("kc1", pd.Timestamp("2026-01-08"))
    assert len(one) == 1 and why == "1 NFL game on file"
    assert h.last("rookie", GAME) == ([], "no NFL games on file")
    assert h.last(None, GAME) == ([], "no NFL games on file")


def test_a_game_with_no_box_score_yet_is_left_out_and_said():
    h = nform.PlayerHistory(_runner_lines(game5_box=False), _player_games())
    last, reason = h.last("kc1", GAME)
    assert "2026-10-04" not in [b["date"] for b in last]       # snap counts alone are not zeros
    assert len(last) == 4 and reason == "4 NFL games on file"
    assert h.missing_box_scores("KC", GAME) == [{"date": "2026-10-04", "opponent": "DEN", "home": False,
                                                 "neutral": False}]
    assert h.missing_box_scores("LV", GAME) == []


def test_every_listed_player_gets_his_last_five_on_a_copy_of_the_lists():
    h = nform.PlayerHistory(_runner_lines(), _player_games())
    top = [{"gsis_id": "kc1", "name": "Runner", "prob": 0.5}]
    every = [dict(top[0]), {"gsis_id": "lac2", "name": "Mover", "prob": None},
             {"gsis_id": "rookie", "name": "New", "prob": None}]
    game = {"kickoff": "2026-10-11T17:00:00Z", "home": "KC", "away": "LV",
            "home_td": top, "home_td_all": every, "away_td": [], "away_td_all": None}
    nform.attach_player_last5(game, h)
    assert "last5" not in top[0] and "last5" not in every[1]    # what the log holds is untouched
    assert len(game["home_td"][0]["last5"]) == 5 and game["home_td"][0]["last5_reason"] is None
    assert [len(p["last5"]) for p in game["home_td_all"]] == [5, 2, 0]
    assert game["home_td_all"][2]["last5_reason"] == "no NFL games on file"
    assert game["away_td"] == [] and game["away_td_all"] is None
    assert game["home_td_last5_missing"] == [] and game["away_td_last5_missing"] == []


# ---------------------------------------------------------------- our call before each game

def _picks():
    """The pick log's entries for KC's games in _games(): keyed by the
    schedule's own game_id, holding the home side's chance."""
    return {
        # KC away at LAC: logged hours before kickoff.
        "2026_01_KC_LAC": {"home": "LAC", "away": "KC", "home_prob": 0.62, "pick": "LAC",
                           "last_logged": "2026-09-09T20:00:00Z"},
        # KC at home, a coin flip; logged one second before kickoff.
        "2026_02_BUF_KC": {"home": "KC", "away": "BUF", "home_prob": 0.5, "pick": "KC",
                           "last_logged": "2026-09-20T16:59:59Z"},
        # Logged at kickoff itself: not before it.
        "2026_03_KC_DEN": {"home": "DEN", "away": "KC", "home_prob": 0.3, "pick": "KC",
                           "last_logged": "2026-09-27T20:25:00Z"},
        # The game the form is for: never in its own last five.
        "2026_04_LV_KC": {"home": "KC", "away": "LV", "home_prob": 0.8, "pick": "KC",
                          "last_logged": "2026-10-04T12:00:00Z"},
    }


def test_each_of_the_last_five_carries_our_call_before_kickoff():
    f = nform.form(_games(), "KC", pd.Timestamp("2026-10-04 17:00"), 2026, picks=_picks())
    by_id = {b["game_id"]: b for b in f["last5"]}
    assert list(by_id) == ["2026_03_KC_DEN", "2026_02_BUF_KC", "2026_01_KC_LAC", "2025_20_KC_BUF"]
    away = by_id["2026_01_KC_LAC"]
    assert away["home"] is False
    assert (away["our_prob"], away["our_favourite"], away["our_reason"]) == (0.38, False, None)
    assert away["logged_at"] == "2026-09-09T20:00:00Z"
    even = by_id["2026_02_BUF_KC"]
    assert (even["our_prob"], even["our_favourite"], even["our_reason"]) == (0.5, "even", None)
    # Last season's playoff game predates the log: not logged, never filled in.
    old = by_id["2025_20_KC_BUF"]
    assert (old["our_prob"], old["our_favourite"], old["logged_at"], old["our_reason"]) == (
        None, None, None, nform.NOT_LOGGED)
    # Without the log (the Teams payload) no call is attached at all.
    assert not any("our_prob" in b for b in nform.form(_games(), "KC", pd.Timestamp("2026-10-04 17:00"),
                                                         2026)["last5"])


def test_a_call_logged_at_or_after_kickoff_is_treated_as_not_logged():
    f = nform.form(_games(), "KC", pd.Timestamp("2026-10-04 17:00"), 2026, picks=_picks())
    late = next(b for b in f["last5"] if b["game_id"] == "2026_03_KC_DEN")
    assert (late["our_prob"], late["our_favourite"], late["logged_at"], late["our_reason"]) == (
        None, None, None, nform.LOGGED_LATE)
    after = nform.our_call({"g": {"home": "KC", "away": "LV", "home_prob": 0.7,
                                  "last_logged": "2026-10-04T17:00:01Z"}}, "g", "KC", pd.Timestamp("2026-10-04 17:00"))
    assert after["our_reason"] == nform.LOGGED_LATE and after["our_prob"] is None
    undated = nform.our_call({"g": {"home": "KC", "away": "LV", "home_prob": 0.7}}, "g", "KC",
                             pd.Timestamp("2026-10-04 17:00"))
    assert undated["our_reason"] == nform.LOGGED_LATE and undated["our_prob"] is None


def test_the_away_side_reads_one_minus_the_logged_home_chance():
    picks = _picks()
    kick = pd.Timestamp("2026-09-10 00:15")
    lac = nform.our_call(picks, "2026_01_KC_LAC", "LAC", kick)
    kc = nform.our_call(picks, "2026_01_KC_LAC", "KC", kick)
    assert (lac["our_prob"], lac["our_favourite"]) == (0.62, True)
    assert (kc["our_prob"], kc["our_favourite"]) == (0.38, False)
    assert lac["our_prob"] + kc["our_prob"] == 1.0
    # Just either side of a half: the favourite flips with the side, never both.
    for hp in (0.500001, 0.499999, 0.852641):
        p = {"g": dict(picks["2026_01_KC_LAC"], home_prob=hp)}
        h, a = nform.our_call(p, "g", "LAC", kick), nform.our_call(p, "g", "KC", kick)
        assert h["our_favourite"] is (hp > 0.5) and a["our_favourite"] is (hp < 0.5)
        assert h["our_prob"] == hp and a["our_prob"] == round(1 - hp, 6)
    # From the form, on the schedule's own sides.
    f = nform.form(_games(), "LAC", pd.Timestamp("2026-10-01"), 2026, picks=picks)
    assert [(b["game_id"], b["home"], b["our_prob"]) for b in f["last5"]] == [("2026_01_KC_LAC", True, 0.62)]


def test_a_game_missing_from_the_log_or_without_a_chance_is_not_logged():
    kick = pd.Timestamp("2026-09-10 00:15")
    picks = _picks()
    assert nform.our_call(picks, "2026_01_NE_MIA", "NE", kick)["our_reason"] == nform.NOT_LOGGED
    assert nform.our_call({}, "2026_01_KC_LAC", "KC", kick)["our_reason"] == nform.NOT_LOGGED
    assert nform.our_call(None, "2026_01_KC_LAC", "KC", kick)["our_reason"] == nform.NOT_LOGGED
    blank = {"2026_01_KC_LAC": dict(picks["2026_01_KC_LAC"], home_prob=None)}
    assert nform.our_call(blank, "2026_01_KC_LAC", "KC", kick)["our_reason"] == nform.NOT_LOGGED
    # An entry that is not this team's game is not its call.
    assert nform.our_call(picks, "2026_01_KC_LAC", "DEN", kick)["our_reason"] == nform.NOT_LOGGED


def test_the_call_is_read_by_the_schedules_zero_padded_game_id():
    """The log is keyed by the schedule's game_id ("2026_01_KC_LAC"): a key
    built without the zero (or a week-1 key for week 10) is never read."""
    picks = {"2026_1_KC_LAC": dict(_picks()["2026_01_KC_LAC"])}
    f = nform.form(_games(), "KC", pd.Timestamp("2026-09-15"), 2026, picks=picks)
    assert f["last5"][0]["game_id"] == "2026_01_KC_LAC"
    assert f["last5"][0]["our_reason"] == nform.NOT_LOGGED
    f = nform.form(_games(), "KC", pd.Timestamp("2026-09-15"), 2026, picks=_picks())
    assert f["last5"][0]["our_prob"] == 0.38
