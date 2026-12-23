"""espn_history: the walk over ESPN's seasons, on a made-up ESPN (no network)."""

import json
from datetime import date

import espn_history as eh


def _event(eid, day, home, away, hg, ag, status="STATUS_FULL_TIME", details=None, year=2020, phase="group-stage"):
    done = status != "STATUS_SCHEDULED"
    return {"id": eid, "date": f"{day}T20:00Z", "season": {"year": year, "slug": phase},
            "competitions": [{"date": f"{day}T20:00Z", "neutralSite": False,
                              "venue": {"address": {"country": "England"}},
                              "status": {"type": {"name": status, "state": "post" if done else "pre",
                                                  "completed": done}},
                              "details": details or [],
                              "competitors": [
                                  {"homeAway": "home", "score": str(hg), "team": {"id": home, "displayName": f"Club {home}",
                                                                                 "abbreviation": home}},
                                  {"homeAway": "away", "score": str(ag), "team": {"id": away, "displayName": f"Club {away}",
                                                                                 "abbreviation": away}}]}]}


def _goal(team, minute):
    return {"scoringPlay": True, "shootout": False, "team": {"id": team}, "clock": {"displayValue": minute}}


class FakeESPN:
    """Two seasons of a cup (2020: Sep 2020 - May 2021, 2021 after it) and
    nothing before 2020 (ESPN answers its 2020 block for an earlier date)."""

    def __init__(self):
        self.asked = []
        self.seasons = {
            2020: ("2020-06-01", "2021-05-31", {
                "2020-10-20": [_event("1", "2020-10-20", "10", "20", 2, 1)],
                "2021-03-09": [_event("2", "2021-03-09", "20", "10", 2, 1, "STATUS_FINAL_AET",
                                      [_goal("20", "30'"), _goal("10", "90'+2'"), _goal("20", "104'")])],
            }),
            2021: ("2021-06-01", "2022-05-31", {
                "2021-09-14": [_event("3", "2021-09-14", "10", "30", 0, 0, year=2021)],
            }),
        }

    def __call__(self, url):
        day = url.split("dates=")[1][:8]
        day = f"{day[:4]}-{day[4:6]}-{day[6:]}"
        self.asked.append(day)
        year = next((y for y, (s, e, _) in self.seasons.items() if s <= day <= e), 2020)
        s, e, days = self.seasons[year]
        body = {"leagues": [{"season": {"year": year, "displayName": f"{year} cup"}, "calendarStartDate": f"{s}T04:00Z",
                             "calendarEndDate": f"{e}T03:59Z", "calendarIsWhitelist": True,
                             "calendar": [f"{d}T07:00Z" for d in sorted(days)]}],
                "events": days.get(day, [])}
        return 200, json.dumps(body).encode()


def test_it_walks_each_season_once_by_its_calendar_and_keeps_the_score_at_90(tmp_path, monkeypatch):
    monkeypatch.setitem(eh.COMPETITIONS, "test.cup", (2019, "11-15"))
    fake = FakeESPN()
    idx = eh.sync(["test.cup"], fetch=fake, log=lambda *a: None, root=tmp_path, today=date(2021, 10, 1), pause=0)
    # 2019-11-15 answered with 2020's block (outside it): a year later, then 2020's days, then 2021's
    assert fake.asked[0] == "2019-11-15" and "2020-10-20" in fake.asked and "2021-03-09" in fake.asked
    assert idx["test.cup"]["2020"]["complete"] is True and idx["test.cup"]["2021"]["complete"] is False
    rows = {r["event_id"]: r for r in eh.read_season("test.cup", 2020, tmp_path)}
    assert (rows["1"]["hg"], rows["1"]["ag"], rows["1"]["hg90"], rows["1"]["ag90"]) == ("2", "1", "2", "1")
    # after extra time: 1-1 at 90 (the 90'+2' goal counts), 2-1 after it
    assert (rows["2"]["hg"], rows["2"]["ag"], rows["2"]["hg90"], rows["2"]["ag90"]) == ("2", "1", "1", "1")
    # a second run asks nothing of the complete season, only the one in play
    fake.asked.clear()
    eh.sync(["test.cup"], fetch=fake, log=lambda *a: None, root=tmp_path, today=date(2021, 10, 1), pause=0)
    assert all(d >= "2021-06-01" for d in fake.asked[1:]) and "2020-10-20" not in fake.asked


def test_a_score_at_90_is_left_empty_where_the_plays_do_not_add_up():
    comp = {"details": [_goal("1", "20'")]}
    assert eh.score_at_90(comp, "1", "2", 2, 1, "STATUS_FINAL_AET") == (None, None)
    assert eh.score_at_90(comp, "1", "2", 2, 1, "STATUS_FULL_TIME") == (2, 1)


def test_every_competition_asked_has_a_first_season_and_a_day_inside_it():
    for slug, (first, md) in eh.COMPETITIONS.items():
        assert 2000 < first <= 2026 and date.fromisoformat(f"{first}-{md}")
    assert list(eh.COMPETITIONS)[:3] == ["uefa.champions", "uefa.europa", "uefa.europa.conf"]
    assert eh.UA == {"User-Agent": "lines-probe/1.0"} and eh.PAUSE >= 0.3
