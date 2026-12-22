"""B1-19: the books' receiving-yards line rides on window TD calls only,
while the month's surplus covers it after every TD call and the reserve,
and is logged beside our projection - "US books' line, not Stake's"."""
import inspect
from datetime import datetime, timezone

import pandas as pd
import pytest
import requests

import nfl_data as nd
import nfl_odds as no
import nfl_predict as npred
from tests.test_nfl_td_prices import EVENT_ID, KICKOFF, NOW, UPCOMING, _load, _Reply


def _outcomes(player, line, over, under):
    return [{"name": "Over", "description": player, "point": line, "price": over},
            {"name": "Under", "description": player, "point": line, "price": under}]


def _event(with_yards=True):
    e = _load("td_event.json")
    lines = {"DraftKings": ("Sam Tight", 54.5, -115, -105), "FanDuel": ("Sam Tight", 55.5, -110, -110),
             "BetMGM": ("Sam Tight", 54.5, -120, 100)}
    if with_yards:
        for book in e["bookmakers"]:
            who, line, over, under = lines[book["title"]]
            book["markets"].append({"key": no.YARDS_MARKET, "outcomes": _outcomes(who, line, over, under)
                                    + _outcomes("Tom Runner Jr.", 12.5, -110, -110)})
    return e


def test_the_line_is_one_a_book_offered_and_the_prices_are_the_books_at_it():
    players, rows = no.parse_yards_event(_event())
    tight = players["Sam Tight"]
    assert tight["line"] == 54.5 and tight["books"] == 3 and tight["books_at_line"] == 2
    assert tight["over"] == no.consensus_price([-115, -120]) and tight["under"] == no.consensus_price([-105, 100])
    assert len(rows) == 12 and {r["side"] for r in rows} == {"Over", "Under"}
    torn = _event()
    torn["bookmakers"][0]["markets"][-1]["outcomes"].append(
        {"name": "Over", "description": "Sam Tight", "point": 54.5, "price": -130})
    # A book at two prices on one side: that side is not counted (its Under still is).
    assert no.parse_yards_event(torn)[0]["Sam Tight"]["over"] == no.consensus_price([-120])


@pytest.mark.parametrize("surplus,calls,allowed", [(20, 16, 4), (10, 16, 0), (16.9, 16, 0)])
def test_the_guard_leaves_every_td_call_and_the_reserve(surplus, calls, allowed):
    assert no.yards_allowed({"surplus": surplus}, calls) == allowed
    assert no.yards_allowed(None, calls) == 0


def _fake_get(calls):
    def get(url, params=None, timeout=None):
        calls.append((url, dict(params or {})))
        if url == no.EVENTS_ENDPOINT:
            return _Reply(_load("events.json"))
        if url == no.EVENT_ODDS_ENDPOINT.format(event_id=EVENT_ID):
            return _Reply(_event(no.YARDS_MARKET in params["markets"]))
        event = next(e for e in _load("events.json") if url == no.EVENT_ODDS_ENDPOINT.format(event_id=e["id"]))
        return _Reply(dict(event, bookmakers=[]))
    return get


def _run(monkeypatch, tmp_path, surplus):
    calls = []
    monkeypatch.setattr(requests, "get", _fake_get(calls))
    monkeypatch.setattr(no, "HISTORY", tmp_path)
    cache = no.empty()
    # LV @ KC is inside the window; MIA @ BUF (36 h 20 min off) gets its early call.
    no.refresh_td(cache, UPCOMING, api_key="K", refresh_asked=False, log=lambda *_: None, now=NOW,
                  clock=lambda: NOW, plan={"surplus": surplus})
    return cache, [p["markets"] for u, p in calls if u != no.EVENTS_ENDPOINT]


def test_window_calls_carry_the_yards_while_the_surplus_covers_them_and_early_calls_never(monkeypatch, tmp_path):
    cache, asked = _run(monkeypatch, tmp_path, surplus=99)
    assert asked == [f"{no.TD_MARKET},{no.YARDS_MARKET}", no.TD_MARKET]      # the early call: never
    assert cache["fetches"][-1]["yards"] == 1 and no.round_cost(cache["fetches"][-1]) == 2 - 1 + 1
    assert cache["yards"]["2026-10-25|LV|KC"]["players"]["Sam Tight"]["line"] == 54.5
    assert cache["yards_skipped"] == {}
    kept = list(tmp_path.rglob("*-yards.csv.gz"))
    assert len(kept) == 1 and len(pd.read_csv(kept[0])) == 12
    # A surplus that covers this run's two TD calls and no more: no yards.
    cache, asked = _run(monkeypatch, tmp_path / "b", surplus=2)
    assert asked == [no.TD_MARKET, no.TD_MARKET] and "yards" not in cache
    assert cache["yards_skipped"] == {"2026-10-25|LV|KC": "credits"} and cache["fetches"][-1]["yards"] == 0


def test_the_log_carries_our_projection_beside_the_line_or_why_not():
    cache = no.empty()
    players, _ = no.parse_yards_event(_event())
    assert no.merge_yards(cache, "2026-10-25|LV|KC", players, _event(), now=NOW)
    names = [("00-1", ["Sam Tight"]), ("00-2", ["Nobody Here"]), ("00-3", ["Tom Runner Jr."])]
    out = no.yards_lines_for(cache, "LV", "KC", KICKOFF, names, {"00-1": 61.24, "00-2": 20.0, "00-3": None}, now=NOW)
    assert out["missing"] is None and [p["gsis_id"] for p in out["players"]] == ["00-1"]
    row = out["players"][0]
    assert (row["proj"], row["line"], row["source"], row["est"]) == (61.2, 54.5, "US books' line, not Stake's", True)
    assert row["over"] is not None and row["under"] is not None
    late = no.yards_lines_for(no.empty() | {"yards_skipped": {"2026-10-25|LV|KC": "credits"}}, "LV", "KC", KICKOFF,
                              names, {"00-1": 61.2}, now=NOW)
    assert late == {"players": [], "missing": no.YARDS_MISSING["credits"]}
    # A reply seen after kickoff is in-play: never kept.
    assert not no.merge_yards(no.empty(), "k", players, _event(), now=datetime(2026, 10, 25, 21, 0, tzinfo=timezone.utc))
    assert '"rec_lines")' in inspect.getsource(npred.log_pick)                # kept with the pick


def test_the_replay_with_the_guard_spares_credits_every_month():
    b = no.budget(nd.load_games(), cache=no.empty(), ufc={"fetches": [{"at": "2026-09-05T10:00:00Z", "status": 200,
                                                                         "credits_used": 9}]})
    assert b["yards"] and all(y["spare"] >= 0 and y["bought"] <= y["wanted"] for y in b["yards"].values())
    assert any("Receiving yards (B1-19)" in line for line in no.budget_lines(b))
