"""The weekly run: which week, picks logged before kickoff only, grading,
the ruled-out quarterback, and the files the app reads."""

import json
import math
from pathlib import Path

import pandas as pd
import pytest

import nfl_odds as no
import nfl_predict as npd
import nfl_sgp as sgp
import nfl_sgp2 as sgp2
import nfl_standalone


def _schedule(played_through):
    """A two-week season and the start of the playoffs: Thursday, Sunday,
    Monday games, played up to `played_through` (inclusive)."""
    rows = [("w1_thu", 2025, 1, "REG", "2025-09-11 00:15"), ("w1_sun", 2025, 1, "REG", "2025-09-14 17:00"),
            ("w1_mon", 2025, 1, "REG", "2025-09-16 00:15"), ("w2_thu", 2025, 2, "REG", "2025-09-19 00:15"),
            ("w2_sun", 2025, 2, "REG", "2025-09-21 17:00"), ("wc", 2025, 19, "WC", "2026-01-10 21:30")]
    g = pd.DataFrame(rows, columns=["game_id", "season", "week", "game_type", "kickoff"])
    g["kickoff"] = pd.to_datetime(g["kickoff"])
    order = list(g["game_id"])
    g["played"] = [order.index(x) <= order.index(played_through) if played_through else False for x in g["game_id"]]
    return g


@pytest.mark.parametrize("now,played_through,expected", [
    ("2025-09-12 12:00", "w1_thu", (2025, 1)),     # between Thursday and Sunday
    ("2025-09-15 12:00", "w1_sun", (2025, 1)),     # Monday night still to come
    ("2025-09-16 12:00", "w1_mon", (2025, 2)),     # week 1 done: the next one
    ("2025-12-30 12:00", "w2_sun", (2025, 19)),    # regular season over: the playoffs
    ("2026-02-20 12:00", "wc", (2025, 19)),        # season over: the last week played
])
def test_the_week_is_the_one_with_the_next_kickoff(now, played_through, expected):
    season, week, _ = npd.current_week(_schedule(played_through), pd.Timestamp(now))
    assert (season, week) == expected


def test_a_quarterback_off_the_active_roster_cannot_start_or_stand_in():
    rosters = pd.DataFrame([
        {"season": 2026, "week": 4, "team": "NYG", "gsis_id": "dart", "status": "RES"},
        {"season": 2026, "week": 6, "team": "NYG", "gsis_id": "winston", "status": "ACT"},
        {"season": 2026, "week": 5, "team": "NYG", "gsis_id": "backup", "status": "INA"},
    ])
    assert npd.off_roster(rosters, 2026, 6) == {"dart"}      # last week's inactive is not this week's
    state = {"team_qbs": {"NYG": [(2026, 1, "dart", 30.0), (2026, 5, "winston", 30.0)]}}
    assert npd.stand_in(state, "NYG", 2026, {("winston", "Jameis Winston")}, set(), {}) == "dart"
    assert npd.stand_in(state, "NYG", 2026, {("winston", "Jameis Winston"), ("dart", None)}, set(), {}) is None


def test_the_roster_keeps_last_weeks_inactives_and_drops_who_left():
    """Who may play for SF in week 9, its latest roster being week 7 (a bye
    in 8): the active, and week 7's game-day inactives - that says nothing
    about week 9 - but not the reserve list, nor a player on another team's
    roster since. A week-9 inactive is out of week 9."""
    from types import SimpleNamespace

    def row(week, team, gsis, status, position="WR"):
        return {"season": 2026, "week": week, "team": team, "gsis_id": gsis, "full_name": gsis.title(),
                "position": position, "status": status}
    rosters = pd.DataFrame([
        row(7, "SF", "purdy", "ACT", "QB"), row(7, "SF", "evans", "INA"), row(7, "SF", "samuel", "INA"),
        row(7, "SF", "guard", "ACT", "G"), row(7, "SF", "ir", "RES", "RB"),
        row(7, "SF", "traded", "ACT", "TE"), row(8, "KC", "traded", "ACT", "TE"),
        row(9, "KC", "kelce", "ACT", "TE"), row(9, "KC", "scratch", "INA"),
        row(8, "KC", "moved", "ACT"), row(9, "KC", "moved", "TRD"), row(9, "DEN", "moved", "ACT"),
        row(6, "SF", "old", "ACT"), row(5, "LV", "x", "ACT"),
    ])
    players = SimpleNamespace(rosters=rosters)
    sf, kc = {"home": "SF"}, {"home": "KC"}
    assert npd._bettable(players, sf, "home", 2026, 9) == [("purdy", "Purdy", "QB"), ("evans", "Evans", "WR"),
                                                           ("samuel", "Samuel", "WR")]
    _, exclude, roster = npd._who_plays(players, sf, "home", [], npd.off_roster(rosters, 2026, 9), 2026, 9)
    assert roster == ["purdy", "evans", "samuel", "guard"] and not exclude & {"evans", "samuel"}
    # This week's roster is out: its inactive is inactive for this game; a
    # player traded this week is the new team's only.
    assert [g for g, _, _ in npd._bettable(players, kc, "home", 2026, 9)] == ["kelce"]
    assert npd.off_roster(rosters, 2026, 9) >= {"scratch", "ir"}
    # Earlier in the season, before week 9's roster: KC's week 8.
    assert [g for g, _, _ in npd._bettable(players, kc, "home", 2026, 8)] == ["traded", "moved"]
    assert npd._bettable(players, {"home": "NYJ"}, "home", 2026, 9) is None


def _game(kickoff="2026-10-25T17:00:00Z", **kw):
    g = {"game_id": "2026_07_LV_KC", "season": 2026, "week": 7, "game_type": "REG",
         "kickoff": kickoff, "home": "KC", "away": "LV", "pick": "KC", "pick_prob": 0.8,
         "home_prob": 0.8, "model_prob": 0.78, "market_prob": 0.81, "market_source": "nflverse",
         "tier": "STRONG", "model_spread": 8.0, "market_spread": 9.5,
         "spread_pick": {"team": "LV", "line": 9.5, "edge": 1.5}, "model_total": 46.0,
         "market_total": 44.5, "total_pick": {"side": "OVER", "line": 44.5, "edge": 1.5}}
    g.update(kw)
    return g


def test_a_pick_is_logged_only_before_kickoff_and_keeps_its_first_time():
    log = {"schema": 1, "picks": {}}
    early, later, after = (pd.Timestamp(t) for t in ("2026-10-20 12:00", "2026-10-25 12:00", "2026-10-25 17:00"))
    assert npd.log_pick(log, _game(), early)
    assert npd.log_pick(log, _game(pick_prob=0.81), later)
    assert not npd.log_pick(log, _game(pick_prob=0.99), after)
    entry = log["picks"]["2026_07_LV_KC"]
    assert entry["pick_prob"] == 0.81
    assert entry["first_logged"] == "2026-10-20T12:00:00Z" and entry["last_logged"] == "2026-10-25T12:00:00Z"


def test_a_re_log_leaves_the_first_numbers_as_they_were_logged():
    """A1-03: the first log's chances, lines and price time are frozen; every
    re-log updates the pick but never `first`. An entry logged before the
    block existed gets a reason, not today's numbers."""
    log = {"schema": 1, "picks": {}}
    early, later = pd.Timestamp("2026-10-20 12:00"), pd.Timestamp("2026-10-25 12:00")
    first_game = _game(market={"as_of": "2026-10-20T11:30:00Z", "home_ml": -400.0, "away_ml": 320.0, "spread": 9.5,
                               "spread_price_home": -110.0, "spread_price_away": -110.0, "books": 7})
    assert npd.log_pick(log, first_game, early)
    frozen = dict(log["picks"]["2026_07_LV_KC"]["first"])
    assert npd.log_pick(log, _game(pick_prob=0.83, model_prob=0.70, market_prob=0.85, market_spread=10.5,
                                   market={"as_of": "2026-10-25T11:50:00Z"}), later)
    entry = log["picks"]["2026_07_LV_KC"]
    assert entry["first"] == frozen and entry["pick_prob"] == 0.83
    assert frozen == {**{k: first_game[k] for k in npd.FIRST_FIELDS},
                      "first_prices": {k: first_game["market"][k] for k in npd.FIRST_PRICES},
                      "price_as_of": "2026-10-20T11:30:00Z", "logged": "2026-10-20T12:00:00Z"}
    # C1-11: the first moneyline and spread prices are frozen with them
    assert frozen["first_prices"]["home_ml"] == -400.0
    old = {"schema": 1, "picks": {"2026_07_LV_KC": {"first_logged": "2026-10-19T12:00:00Z", "pick_prob": 0.8}}}
    assert npd.log_pick(old, _game(), later)
    assert old["picks"]["2026_07_LV_KC"]["first"] == {"reason": npd.FIRST_MISSING}


def _final(home, away):
    return pd.DataFrame([{"game_id": "2026_07_LV_KC", "played": True, "home_score": home, "away_score": away}])


@pytest.mark.parametrize("home,away,correct,ats,total", [
    (31, 10, True, False, False),     # KC by 21: covers 9.5; 41 under 44.5
    (20, 17, True, True, False),      # KC by 3: LV +9.5 covers
    (17, 20, False, True, False),
    (27, 27, None, True, True),       # a tie voids the pick; LV +9.5 covers; 54 over
])
def test_grading(home, away, correct, ats, total):
    log = {"schema": 1, "picks": {"2026_07_LV_KC": dict(_game())}}
    assert npd.grade(log, _final(home, away)) == 1
    p = log["picks"]["2026_07_LV_KC"]
    assert p["correct"] == correct and p["spread_correct"] == ats and p["total_correct"] == total
    assert npd.grade(log, _final(home, away)) == 0   # graded once


def test_a_ruled_out_starter_is_replaced_by_the_last_one(built, games):
    frame, state = built
    row = frame[frame["played"]].iloc[-1].copy()
    names = npd._qb_names(games)
    starter = row["home_qb_used"]
    injuries = pd.DataFrame([{"season": row["season"], "week": row["week"], "team": row["home"],
                              "gsis_id": starter, "position": "QB", "full_name": names.get(starter, "X"),
                              "report_status": "Out", "report_primary_injury": "Ankle"}])
    team_qbs = {row["home"]: [(row["season"], row["kickoff"], "00-BACKUP", 20.0),
                              (row["season"], row["kickoff"], starter, 30.0)]}
    state = dict(state, team_qbs=team_qbs)
    new, replaced = npd.replace_ruled_out(row, state, injuries, names, row["season"], row["week"])
    assert replaced == {"home": names.get(starter, starter)}
    assert new["home_qb_used"] == "00-BACKUP" and new["home_qb_source"] == "replaced"


@pytest.mark.parametrize("status,replaced", [("Doubtful", True), ("Questionable", False)])
def test_a_doubtful_starter_counts_as_out_and_a_questionable_one_still_starts(built, games, status, replaced):
    """A1-01 step 1: Doubtful is replaced like Out, and the card says why;
    Questionable is left alone until step 2 is measured."""
    frame, state = built
    row = frame[frame["played"]].iloc[-1].copy()
    names = npd._qb_names(games)
    starter = row["home_qb_used"]
    injuries = pd.DataFrame([{"season": row["season"], "week": row["week"], "team": row["home"],
                              "gsis_id": starter, "position": "QB", "full_name": names.get(starter, "X"),
                              "report_status": status, "report_primary_injury": "Ankle"}])
    state = dict(state, team_qbs={row["home"]: [(row["season"], row["kickoff"], "00-BACKUP", 20.0),
                                                (row["season"], row["kickoff"], starter, 30.0)]})
    new, got = npd.replace_ruled_out(row, state, injuries, names, row["season"], row["week"])
    assert bool(got) == replaced and (new["home_qb_used"] == "00-BACKUP") == replaced
    if replaced:
        assert npd.why_replaced(injuries, row["season"], row["week"], row["home"], starter,
                                names.get(starter)) == "listed Doubtful"
    assert npd.why_replaced(injuries.iloc[0:0], row["season"], row["week"], row["home"], starter,
                            names.get(starter)) == "off the active roster"


def test_a_stand_in_must_be_this_seasons_and_not_someone_elses_starter():
    names = {"A": "Starter", "B": "Old Backup", "C": "Traded", "D": "Relief"}
    state = {"team_qbs": {"ATL": [(2025, 1, "B", 30.0), (2026, 2, "D", 12.0), (2026, 3, "C", 25.0)]}}
    out = {("A", "Starter")}
    assert npd.stand_in(state, "ATL", 2026, out, set(), names) == "C"
    assert npd.stand_in(state, "ATL", 2026, out, {"C"}, names) == "D"     # C starts elsewhere
    assert npd.stand_in(state, "ATL", 2026, out | {("D", "Relief")}, {"C"}, names) is None  # never 2025's B


@pytest.fixture(scope="module")
def run_output(tmp_path_factory, games):
    out = tmp_path_factory.mktemp("app")
    log = out / "log.json"
    now = games[games["played"]]["kickoff"].iloc[-1] + pd.Timedelta(hours=6)
    produced = npd.run(sync=False, now=now, out_dir=out, log_path=log, log=lambda *_: None,
                       cache_path=out / "odds_cache.json", api_key="")
    return out, log, produced


def test_the_run_writes_the_three_files_the_app_reads(run_output):
    out, _, produced = run_output
    for name in ("week", "teams", "performance"):
        text = (out / f"{name}.json").read_text()
        assert "NaN" not in text and "Infinity" not in text
        assert json.loads(text)["schema"] == 1
    week = json.loads((out / "week.json").read_text())
    assert week["games"] and {"label", "season", "caveats", "tiers"} <= set(week)
    for g in week["games"]:
        assert g["status"] in ("final", "in progress", "upcoming")
        assert {"home_form", "away_form", "home_injuries", "away_injuries"} <= set(g)
        # C1-08: every listed player's status by gsis id, the cut lists included
        listed = {i["gsis_id"]: i["status"] for s in ("home", "away") for i in g[f"{s}_injuries"] if i.get("gsis_id")}
        assert listed.items() <= g["injury_status"].items()
        assert len(g["injury_status"]) <= g["home_injuries_total"] + g["away_injuries_total"]
        if g["status"] == "upcoming":
            assert 0.5 <= g["pick_prob"] < 1 and g["pick"] in (g["home"], g["away"])
            assert g["tier"] in ("STRONG", "SOLID", "LEAN", "TOSS-UP")
        elif not g.get("logged_at"):
            assert g["pick"] is None    # no pick invented after kickoff
    teams = json.loads((out / "teams.json").read_text())
    assert len(teams["teams"]) == 32


def test_every_upcoming_pick_is_logged(run_output):
    _, log, produced = run_output
    picks = json.loads(log.read_text())["picks"]
    upcoming = [g for g in produced if g["status"] == "upcoming"]
    assert {g["game_id"] for g in upcoming} <= set(picks)


def test_the_standalone_page_carries_the_data(run_output, tmp_path):
    out, _, _ = run_output
    page = nfl_standalone.build(tmp_path / "x.html", out)
    html = page.read_text()
    assert "window.__YOURNFL_DATA__" in html and 'type="module"' not in html
    assert 'rel="manifest"' not in html


def test_upcoming_games_carry_the_likeliest_scorers(run_output):
    out, _, produced = run_output
    week = json.loads((out / "week.json").read_text())
    for g in week["games"]:
        if g["status"] != "upcoming":
            continue
        for side in ("home_td", "away_td"):
            picks = g[side]
            assert 0 < len(picks) <= npd.TD_SHOWN
            probs = [p["prob"] for p in picks]
            assert probs == sorted(probs, reverse=True) and all(0 < p < 1 for p in probs)
            assert all(p["status"] != "out" for p in picks)
    perf = json.loads((out / "performance.json").read_text())
    assert perf["td"]["model"] and "td" in week["caveats"]


def test_every_bettable_player_is_listed_logged_and_metered(run_output):
    out, log, _ = run_output
    week = json.loads((out / "week.json").read_text())
    picks = json.loads(log.read_text())["picks"]
    upcoming = [g for g in week["games"] if g["status"] == "upcoming"]
    for g in upcoming:
        for side in ("home", "away"):
            top, full = g[f"{side}_td"], g[f"{side}_td_all"]
            # The whole list starts with the top three, ranked, nobody ruled out.
            assert [p["gsis_id"] for p in full[:len(top)]] == [p["gsis_id"] for p in top]
            assert len(full) > len(top) and [p["rank"] for p in full] == list(range(1, len(full) + 1))
            assert len({p["gsis_id"] for p in full}) == len(full)
            assert all(p["status"] != "out" for p in full)
            assert all(p["prob"] is None or 0 < p["prob"] < 1 for p in full)
            assert all(p["prob"] is not None for p in top)
            for p in full:
                assert set(p["meters"]) == {"top3", "rest"}
                assert p["meters"]["top3"]["n"] == 0 or 0 <= p["meters"]["top3"]["rate"] <= 1
            # Logged before kickoff as shown, without the meters.
            logged = picks[g["game_id"]][f"{side}_td_all"]
            assert [p["gsis_id"] for p in logged] == [p["gsis_id"] for p in full]
            assert all("meters" not in p for p in logged)
        assert set(g["td_meters"]) == {"home", "away"}
    perf = json.loads((out / "performance.json").read_text())
    assert {"overall", "by_week", "teams", "players", "definition"} <= set(perf["td_meters"])
    assert perf["td"]["by_usage"]["ships"]["3+"] is True
    teams = json.loads((out / "teams.json").read_text())
    assert all(set(t["td_meters"]) == {"top3", "rest"} for t in teams["teams"])
    assert "td_meters" in week["caveats"]


def test_upcoming_games_carry_their_four_tickets_logged_and_the_meters(run_output):
    out, log, _ = run_output
    week = json.loads((out / "week.json").read_text())
    picks = json.loads(log.read_text())["picks"]
    upcoming = [g for g in week["games"] if g["status"] == "upcoming"]
    for g in week["games"]:
        if g["status"] == "upcoming":
            # The live rule's (v2) four, from the pick: unbuilt with the one
            # reason where the game is not confident.
            assert [t["kind"] for t in g["tickets"]] == list(sgp2.KINDS)
            assert picks[g["game_id"]]["tickets"] == g["tickets"]          # logged as shown
            assert g["tickets_v1"] is None                                  # a fresh log: no v1 kept
            confident = sgp2.eligible(g["pick_prob"])
            if not confident:
                assert g["tickets_reason"] == sgp2.not_confident(sgp2.CONFIDENT)
            for t in g["tickets"]:
                assert t["version"] == npd.LIVE_VERSION == sgp2.VERSION and t["est"] is True
                assert t["pick"] == g["pick"] and t["confident_game"] is confident
                assert (t["confident"], t["td_floor"]) == (sgp2.CONFIDENT, sgp2.TD_FLOOR)
                if not t["built"]:
                    assert t["reason"] and not t["legs"]
                    continue
                assert confident
                assert all(leg["team"] == g["pick"] for leg in t["legs"] if leg["kind"] in ("WIN", "SPREAD"))
                assert all(leg["chance"] >= sgp2.TD_FLOOR or (t["kind"] == "rookie" and leg["rookie"])
                           for leg in t["legs"] if leg["kind"] == "TD")
                assert len(t["legs"]) == sgp.LEGS[t["kind"]] and 0 < t["chance"] < 1
                assert (t["est_payout"] is None) == (t["est_payout_reason"] is not None)
                for leg in t["legs"]:
                    assert 0 < leg["chance"] < 1
                    assert (leg["decimal"] is None) == (leg["price_missing"] is not None)
        elif g["game_id"] not in picks:
            # A game that started before any run logged it: nothing built after kickoff.
            assert g["tickets"] is None and g["tickets_reason"] == npd.NO_TICKETS_LOGGED
    s = week["sgp"]
    assert {"version", "kinds", "legs", "stake", "history", "live", "caveats", "v1"} <= set(s)
    assert s["version"] == sgp2.VERSION and set(s["live"]["kinds"]) == set(sgp2.KINDS)
    assert s["live"]["games"] == len(upcoming) and s["live"]["graded_games"] == 0
    assert s["live"]["confident_games"] == sum(sgp2.eligible(g["pick_prob"]) for g in upcoming)
    assert (s["confident"], s["td_floor"]) == (sgp2.CONFIDENT, sgp2.TD_FLOOR)
    assert s["v1"]["version"] == sgp.VERSION and s["v1"]["retired"] is True and s["v1"]["live"]["games"] == 0


def test_every_td_candidate_carries_his_anytime_td_price_or_why_not(run_output):
    """No key in the test run: nothing is bought, so every candidate's price
    is missing with the reason td_prices_for gives - shown and logged."""
    out, log, _ = run_output
    week = json.loads((out / "week.json").read_text())
    picks = json.loads(log.read_text())["picks"]
    upcoming = [g for g in week["games"] if g["status"] == "upcoming"]
    assert upcoming
    reasons = set(no.TD_PRICE_MISSING.values())
    for g in upcoming:
        for side in npd.TD_LISTS:
            assert g[side]
            for p in g[side]:
                assert p["price"]["american"] is None and p["price"]["missing"] in reasons
                assert p["price"]["est"] is True
            assert [p["price"] for p in picks[g["game_id"]][side]] == [p["price"] for p in g[side]]
    assert week["caveats"]["td_odds"] == no.TD_ODDS_NOTE


def test_every_listed_td_player_carries_his_last_five_before_kickoff_never_logged(run_output):
    """Beside every player in the four lists: his last games before this
    one's kickoff, newest first, at most five, with the reason when fewer -
    shown in week.json, never written to the pick log."""
    import nfl_data as nd
    out, log, _ = run_output
    week = json.loads((out / "week.json").read_text())
    picks = json.loads(log.read_text())["picks"]
    listed = 0
    for g in week["games"]:
        day = nd.eastern_day(g["kickoff"])
        for side in npd.TD_LISTS:
            for p in g.get(side) or []:
                last = p["last5"]
                assert len(last) <= 5 and (p["last5_reason"] is None) == (len(last) == 5)
                if len(last) < 5:
                    assert p["last5_reason"].endswith(" on file")
                dates = [b["date"] for b in last]
                assert dates == sorted(dates, reverse=True) and all(d < day for d in dates)
                for b in last:
                    assert b["tds"] >= 0 and b["scored"] == (b["tds"] >= 1)
                    assert b["opponent"] != b["team"] and b["home"] in (True, False)
                listed += 1
        for side in ("home", "away"):
            assert isinstance(g[f"{side}_td_last5_missing"], list)
    assert listed
    for entry in picks.values():
        for side in npd.TD_LISTS:
            assert all("last5" not in p for p in entry.get(side) or [])


def test_each_teams_last_five_carry_our_call_only_from_the_log(run_output):
    """The test run starts from an empty log: every game in a team's last
    five predates it, so none carries a chance - the reason, and nothing
    borrowed from the market or the model."""
    import nfl_form as nform
    out, _, _ = run_output
    week = json.loads((out / "week.json").read_text())
    seen = 0
    for g in week["games"]:
        for side in ("home", "away"):
            for b in g[f"{side}_form"]["last5"]:
                assert b["game_id"] and b["date"] < g["kickoff"][:10]
                assert (b["our_prob"], b["our_favourite"], b["logged_at"]) == (None, None, None)
                assert b["our_reason"] == nform.NOT_LOGGED
                seen += 1
    assert seen


def test_touchdown_picks_are_graded_from_the_box_score():
    log = {"schema": 1, "picks": {"g": {"final": {"home": 24, "away": 17},
                                        "home_td": [{"gsis_id": "a", "name": "A"}, {"gsis_id": "b", "name": "B"},
                                                    {"gsis_id": "d", "name": "D"}],
                                        "away_td": [{"gsis_id": "c", "name": "C"}]}}}
    box = pd.DataFrame({"game_id": ["g", "g"], "player_id": ["a", "c"],
                        "rushing_tds": [1, 0], "receiving_tds": [0, 0]})
    snaps = pd.DataFrame({"game_id": ["g", "g", "g"], "player": ["A", "B", "C"],
                          "offense_snaps": [50, 30, 40], "defense_snaps": [0, 0, 0]})
    assert npd.grade_touchdowns(log, pd.DataFrame(columns=box.columns), snaps) == 0   # box score not in yet
    assert npd.grade_touchdowns(log, box) == 0                # b and d: no box line, no snaps yet
    assert npd.grade_touchdowns(log, box, snaps) == 1
    p = log["picks"]["g"]
    assert [t["scored"] for t in p["home_td"]] == [True, False, None] and p["away_td"][0]["scored"] is False
    assert p["home_td"][2]["played"] is False                 # D took no snap: not a miss
    assert npd.grade_touchdowns(log, box, snaps) == 0


def test_byes_are_the_teams_without_a_regular_season_game():
    slate = pd.DataFrame({"home": ["KC", "BUF"], "away": ["LV", "MIA"]})
    assert len(npd.byes(slate, "REG")) == 28 and "KC" not in npd.byes(slate, "REG")
    assert npd.byes(slate, "WC") == []


def test_upcoming_games_carry_projected_leaders(run_output):
    out, _, _ = run_output
    week = json.loads((out / "week.json").read_text())
    upcoming = [g for g in week["games"] if g["status"] == "upcoming"]
    for g in upcoming:
        for side in ("home_leaders", "away_leaders"):
            leaders = g[side]
            # Shape only: whether a team has a projectable quarterback this
            # week depends on the snapshot, and a snapshot never gates a run.
            assert set(leaders) <= {"passing", "rushing", "receiving"}
            assert all(l["yards"] >= 0 and l["status"] != "out" for l in leaders.values())
    perf = json.loads((out / "performance.json").read_text())
    assert perf["props"]["model"] and "props" in week["caveats"]


def test_yardage_leaders_are_graded_from_the_box_score():
    log = {"schema": 1, "picks": {"g": {"final": {"home": 24, "away": 17},
                                        "home_leaders": {"passing": {"gsis_id": "a", "yards": 250.0},
                                                         "receiving": {"gsis_id": "b", "yards": 70.0}},
                                        "away_leaders": {"rushing": {"gsis_id": "c", "yards": 60.0}}}}}
    for leaders in ("home_leaders", "away_leaders"):
        for l, name in zip(log["picks"]["g"][leaders].values(), ("A", "B") if leaders == "home_leaders" else ("C",)):
            l["name"] = name
    box = pd.DataFrame({"game_id": ["g", "g"], "player_id": ["a", "b"], "passing_yards": [301.0, 0.0],
                        "rushing_yards": [5.0, 0.0], "receiving_yards": [0.0, 44.0]})
    # C has no box line and the snap counts are not in: wait.
    assert npd.grade_yards(log, box) == 0
    snaps = pd.DataFrame({"game_id": ["g", "g", "g"], "player": ["A", "B", "Z"],
                          "offense_snaps": [60, 50, 40], "defense_snaps": [0, 0, 0]})
    assert npd.grade_yards(log, box, snaps) == 1
    p = log["picks"]["g"]
    assert p["home_leaders"]["passing"]["over"] is True and p["home_leaders"]["receiving"]["over"] is False
    # C took no snap: the projection was "if he plays", so it is not a miss.
    assert p["away_leaders"]["rushing"]["played"] is False and p["away_leaders"]["rushing"]["over"] is None


def test_a_pick_carries_the_code_stamp_and_an_edit_to_the_engine_changes_it(tmp_path):
    """G1-13: the engine's Python, by name and content; an edit moves the
    stamp, nothing else does; log_pick keeps it with the pick."""
    import shutil
    for f in sorted(Path(npd.__file__).resolve().parent.glob("*.py"))[:3]:
        shutil.copy(f, tmp_path / f.name)
    before = npd.code_stamp(tmp_path)
    assert before == npd.code_stamp(tmp_path) and len(before) == 16
    first = sorted(tmp_path.glob("*.py"))[0]
    first.write_text(first.read_text() + "\n# an edit\n")
    assert npd.code_stamp(tmp_path) != before
    log = {"schema": 1, "picks": {}}
    marks = {"code": before, "data_through": "2026-12-22T01:15:00Z"}
    assert npd.log_pick(log, _game(), pd.Timestamp("2026-10-20 12:00"), marks)
    assert {k: log["picks"]["2026_07_LV_KC"][k] for k in marks} == marks
