"""soccer_elo, the cross-league rating, and soccer_comps' rows - on made-up
results only (no stored data)."""
import numpy as np
import pandas as pd

import soccer_comps as sc
import soccer_elo as se


def g(day, league, home, away, hg=None, ag=None, kind="domestic", country="X", tier=1, neutral=False,
      hc=None, ac=None):
    return {"day": day, "kind": kind, "league": league, "home": home, "away": away, "hg": hg, "ag": ag,
            "neutral": neutral, "home_country": hc or country, "away_country": ac or country, "tier": tier}


def test_a_day_is_rated_from_the_ratings_at_its_start():
    games = pd.DataFrame([g("2020-01-01", "A", "a", "b", 3, 0), g("2020-01-01", "A", "a", "c", None, None),
                          g("2020-01-02", "A", "a", "c")])
    res, w = se.walk(games)
    # both rows of the first day see a at 0; the next day sees its win
    assert res.loc[0, "t_home"] == res.loc[1, "t_home"] == 0.0
    assert res.loc[2, "t_home"] > 0 and w.n["a"] == 1 and w.n["c"] == 0


def test_a_margin_and_the_home_edge_move_the_ratings_as_elo_does():
    games = pd.DataFrame([g("2020-01-01", "A", "a", "b", 1, 0)])
    _, w = se.walk(games)
    e = se.expect(se.H)
    assert np.isclose(w.r["a"], se.K_CLUB * (1 - e)) and np.isclose(w.r["b"], -w.r["a"])
    games = pd.DataFrame([g("2020-01-01", "A", "a", "b", 4, 0, neutral=True)])
    _, w = se.walk(games)
    assert np.isclose(w.r["a"], se.K_CLUB * (11 + 4) / 8 * 0.5)


def test_only_a_tie_between_two_leagues_moves_a_league():
    games = pd.DataFrame([g("2020-01-01", "A", "a1", "a2", 2, 0, country="X"),
                          g("2020-01-02", "B", "b1", "b2", 2, 0, country="Y"),
                          g("2020-02-01", "UCL", "a1", "b1", 3, 0, kind="cup", hc="X", ac="Y")])
    _, w = se.walk(games, k_league=10)
    assert w.L["A"] > 0 and np.isclose(w.L["A"], -w.L["B"])
    _, w0 = se.walk(games, k_league=0)
    assert w0.L["A"] == w0.L["B"] == 0


def test_a_cup_club_with_no_league_is_in_its_country_and_a_division_starts_below():
    games = pd.DataFrame([dict(g("2020-01-01", "UCL", "x", "y", 1, 1, kind="cup", hc="Croatia"), away_country=None),
                          g("2020-01-02", "A2", "p", "q", 1, 0, tier=2, country="X")])
    _, w = se.walk(games, unknown_l=-100)
    assert w.league_of["x"] == "C:Croatia" and w.L["C:Croatia"] == -100 and w.league_of["y"] == "C:?"
    assert w.L["A2"] == -se.TIER_STEP


def test_a_promoted_club_keeps_its_strength():
    rows = [g("2020-01-01", "A2", "p", "q", 5, 0, tier=2)]
    rows += [g("2021-01-01", "A", "p", "z", None, None)]
    res, w = se.walk(pd.DataFrame(rows))
    before = -se.TIER_STEP + se.K_CLUB * (11 + 5) / 8 * (1 - se.expect(se.H))
    assert np.isclose(res.loc[1, "t_home"], before) and w.league_of["p"] == "A"


def test_the_ordered_logit_fits_a_home_edge_and_a_gap():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1.5, 4000)
    h = np.ones_like(x)
    truth = (0.8, 0.3, -0.9, 0.3)
    p = se.ordered_probs(truth, x, h)
    y = np.array([rng.choice(3, p=r / r.sum()) for r in p])
    b, c, t1, t2 = se.fit_ordered(x, h, y)
    assert abs(b - 0.8) < 0.1 and t2 > t1
    b0, *_ = se.fit_ordered(x, h, y, with_gap=False)
    assert b0 == 0.0
    assert np.allclose(se.ordered_probs((b, c, t1, t2), x, h).sum(axis=1), 1, atol=1e-6)


def ev(eid, comp, kick, hid, aid, hg="", ag="", hg90="", ag90="", phase="group-stage", status="STATUS_FULL_TIME",
       state="post", completed="True", country="England", season="2020"):
    return {"event_id": eid, "comp": comp, "kickoff_utc": kick, "home_id": hid, "away_id": aid, "home": hid,
            "away": aid, "hg": hg, "ag": ag, "hg90": hg90, "ag90": ag90, "phase": phase, "status": status,
            "state": state, "completed": completed, "venue_country": country, "season": season, "neutral": ""}


def test_cup_rows_judge_the_90_minutes_and_keep_extra_time_for_the_rating():
    rows = [ev("1", "UCL", "2020-10-01T19:00Z", "359", "86", "2", "1", "2", "1"),
            ev("2", "UCL", "2020-10-02T19:00Z", "86", "359", "3", "2", "", "", status="STATUS_FINAL_AET"),
            ev("3", "UCL", "2020-10-03T19:00Z", "86", "359", status="STATUS_POSTPONED", completed="False"),
            ev("4", "UCL", "2020-10-04T19:00Z", "86", "359", state="pre", completed="False")]
    t = sc.comp_games(rows, ids={"359": "England|Arsenal"}, countries={})
    assert list(t["event_id"]) == ["1", "2", "4"]             # postponed: not a result
    assert t.loc[0, "home"] == "England|Arsenal" and t.loc[0, "away"] == "espn|86"
    assert t.loc[0, "y"] == 0 and pd.isna(t.loc[1, "y"]) and t.loc[1, "hg"] == 3
    assert pd.isna(t.loc[2, "hg"]) and not t.loc[2, "final"]


def test_the_main_stage_leaves_the_qualifiers_out():
    k = lambda p, kick="2020-10-01T19:00Z": {"comp": "UCL", "phase": p, "kickoff_utc": kick, "season": "2020"}  # noqa: E731
    assert not sc.is_main(k("qualifying-third-round")) and not sc.is_main(k("preliminary-round"))
    assert not sc.is_main(k("playoffs", "2020-08-25T19:00Z")) and not sc.is_main(k("play-off-round", "2020-08-25T19:00Z"))
    assert sc.is_main(k("group-stage")) and sc.is_main(k("league-phase")) and sc.is_main(k("final"))
    assert sc.is_main(k("knockout-round-playoffs", "2021-02-15T20:00Z"))
    assert sc.is_main({"comp": "KSA", "phase": "", "kickoff_utc": "2020-08-01T18:00Z", "season": "2020"})


def test_a_club_needs_two_agreeing_home_grounds_for_a_country():
    rows = [ev("1", "UCL", "2015-10-01T19:00Z", "a", "b", country="Croatia"),
            ev("2", "UCL", "2015-11-01T19:00Z", "a", "c", country="Croatia"),
            ev("3", "UCL", "2015-12-01T19:00Z", "d", "a", country="Austria"),
            ev("4", "UCL", "2016-05-01T19:00Z", "a", "d", country="Spain", phase="final")]
    got = sc.home_countries(rows)
    assert {k: v for k, v in got.items() if k not in sc.CLUB_COUNTRY} == {"a": "Croatia"}
    # a club whose venues name the wrong country, checked by hand, is its own
    wrong = [ev("5", "UCL", "2015-10-01T19:00Z", "433", "b", country="Austria"),
             ev("6", "UCL", "2015-11-01T19:00Z", "433", "c", country="Austria")]
    assert sc.home_countries(wrong)["433"] == "Czechia"


def test_a_match_espn_lists_twice_is_kept_once(tmp_path):
    import espn_history as eh
    for slug, eid in (("uefa.champions", "1"), ("uefa.champions", "2"), ("uefa.europa", "0")):
        r = {k: "" for k in eh.COLUMNS}
        r.update(event_id=eid, slug=slug, season="2011", kickoff_utc="2011-08-02T18:00Z", home_id="10", away_id="20")
        eh.write_season(eh.read_season(slug, 2011, tmp_path) + [r], slug, 2011, tmp_path)
    rows = sc.load_history(["UCL", "UEL"], root=tmp_path)
    assert [(r["comp"], r["event_id"]) for r in rows] == [("UCL", "1")]


def test_the_cup_club_table_names_football_data_clubs_only_once_checked():
    assert not set(sc.CUP_CLUBS) & set(sc.CUP_CLUBS_NOT)
    m = sc.club_map()
    assert m["502"] == "Finland|HJK" and "17497" not in m
    assert all(k.count("|") == 1 for k in m.values())
