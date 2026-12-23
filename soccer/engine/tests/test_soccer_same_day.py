"""E1-02: a match only ESPN lists closes at ESPN's same-day kickoff less 60
minutes, not 00:00 UK - only on a read made on its own UK day and unchanged
since the read before - and the rule switches itself off when more than 1%
of the picks it kept open are void. Rows made up in the feeds' own schema."""
import pandas as pd

import soccer_data as sd
import soccer_feed as sfeed
import soccer_log as sl
import soccer_predict as sp
import soccer_schedule as ssch

SILENT = lambda *_: None                     # noqa: E731
K = pd.Timestamp("2027-01-08 19:45")          # a Friday evening kickoff, UTC (= UK in winter)


def _espn(seen="2027-01-06T09:00:00Z", request="espn:E2:20270108", **kw):
    r = sfeed._row(source="espn", source_id="1", request=request, league="E2", season=2026, home="Oxford",
                   away="Reading", home_name="Oxford", away_name="Reading", kickoff_utc=f"{K:%Y-%m-%dT%H:%M:%SZ}",
                   time_confirmed=True, uk_date="2027-01-08", date_hint="2027-01-08", status="scheduled",
                   status_detail="STATUS_SCHEDULED", hg=None, ag=None, seen_at=seen)
    r.update(kw)
    return r


def _match(read_at, rows=None):
    snap = {"rows": rows or [_espn()], "requests": {"espn:E2:20270108": read_at}}
    return sfeed.reconciled(snap, log=SILENT)[0]


def test_before_match_day_the_close_is_kickoff_less_an_hour():
    m = _match("2027-01-07T20:00:00Z")
    assert m["sources"] == ["espn"] and m["espn_read_at"] == "2027-01-07T20:00:00Z"
    assert ssch.same_day_close(m, pd.Timestamp("2027-01-07 21:00")) == K - pd.Timedelta(minutes=60)


def test_on_match_day_only_a_same_day_read_unchanged_since_the_last_keeps_it_open():
    day = pd.Timestamp("2027-01-08 14:00")
    assert ssch.same_day_close(_match("2027-01-08T13:50:00Z"), day) == K - pd.Timedelta(minutes=60)
    assert ssch.same_day_close(_match("2027-01-07T20:00:00Z"), day) is None                 # no read today
    changed = _match("2027-01-08T13:50:00Z", [_espn(seen="2027-01-08T13:50:00Z")])
    assert ssch.same_day_close(changed, day) is None                                         # first read so
    fd = sfeed._row(source="fixturedownload", source_id="x", request="fd:E2", league="E2", season=2026,
                    home="Oxford", away="Reading", home_name="Oxford", away_name="Reading",
                    kickoff_utc=f"{K:%Y-%m-%dT%H:%M:%SZ}", time_confirmed=False, uk_date="2027-01-08",
                    date_hint="2027-01-08", status="scheduled", status_detail=None, hg=None, ag=None,
                    seen_at="2027-01-06T09:00:00Z")
    both = _match("2027-01-08T13:50:00Z", [_espn(), fd])
    assert both["time_confirmed"] and ssch.same_day_close(both, day) is None                  # not ESPN's alone
    live = _match("2027-01-08T13:50:00Z", [_espn(status="live", status_detail="STATUS_FIRST_HALF")])
    assert ssch.same_day_close(live, day) is None


def _schedule(now, read_at, same_day=None):
    m = _match(read_at)
    empty = sd.frame([])
    fx = sd.frame([])
    fx["fetched_at"] = pd.Series(dtype="datetime64[ns]")
    return ssch.schedule(empty, fx, [m], now, log=SILENT, leagues=["E2"], same_day=same_day)


def test_the_schedule_closes_by_the_rule_and_says_so_and_not_when_switched_off():
    mid = "E2-20270108-oxford-reading"
    s = _schedule(pd.Timestamp("2027-01-08 14:00"), "2027-01-08T13:50:00Z")
    assert s.info[mid]["freeze_at"] == K - pd.Timedelta(minutes=60)
    assert s.info[mid]["close_rule"] == ssch.SAME_DAY_RULE
    off = _schedule(pd.Timestamp("2027-01-08 14:00"), "2027-01-08T13:50:00Z", same_day=False)
    assert off.info[mid]["freeze_at"] == ssch.midnight_uk(K) and off.info[mid]["close_rule"] is None
    stale = _schedule(pd.Timestamp("2027-01-08 14:00"), "2027-01-07T20:00:00Z")
    assert stale.info[mid]["freeze_at"] == ssch.midnight_uk(K) and stale.info[mid]["close_rule"] is None


def test_a_pick_logged_the_day_before_is_logged_again_on_the_day_only_under_the_rule():
    early = {"match_id": "E2-20270108-oxford-reading", "league": "E2", "season": 2026, "kickoff": f"{K:%Y-%m-%dT%H:%M:%SZ}",
             "home": "Oxford", "away": "Reading", "pick": "H", "p_h": 0.4, "p_d": 0.3, "p_a": 0.3, "market": None,
             "freeze_at": f"{K - pd.Timedelta(minutes=60):%Y-%m-%dT%H:%M:%SZ}", "close_rule": ssch.SAME_DAY_RULE}
    log = {"picks": {}}
    assert sl.log_pick(log, early, pd.Timestamp("2027-01-07 21:00"))
    priced = dict(early, pick="A", p_a=0.45, market={"p_h": 0.3, "p_d": 0.25, "p_a": 0.45})
    assert sl.log_pick(log, priced, pd.Timestamp("2027-01-08 14:30"))              # the rule held: re-logged, priced
    assert log["picks"][early["match_id"]]["market"]
    shut = dict(priced, freeze_at=f"{ssch.midnight_uk(K):%Y-%m-%dT%H:%M:%SZ}", close_rule=None, pick="D")
    assert not sl.log_pick(log, shut, pd.Timestamp("2027-01-08 15:00"))            # no qualifying read: closed
    assert log["picks"][early["match_id"]]["pick"] == "A"


def _used(n, void=0):
    picks = {}
    for i in range(n):
        picks[str(i)] = {"close_rule": ssch.SAME_DAY_RULE, "kickoff": "2027-01-08T19:45:00Z",
                         "last_logged": "2027-01-08T14:30:00Z", "market": {"p_h": 0.4} if i % 2 else None,
                         "final": {"result": "H"}, "correct": True, **({"void": "logged after kickoff"} if i < void else {})}
    picks["before"] = {"close_rule": ssch.SAME_DAY_RULE, "kickoff": "2027-01-08T19:45:00Z",
                       "last_logged": "2027-01-07T20:00:00Z", "void": "logged after kickoff"}    # not the rule's
    return {"picks": picks}


def test_the_guard_counts_the_rules_own_picks_and_trips_past_one_percent():
    g = sp.same_day_guard(_used(200, void=2))
    assert g["picks"] == 200 and g["priced"] == 100 and g["void"] == 2 and g["void_rate"] == 0.01 and g["on"]
    assert not sp.same_day_guard(_used(200, void=3))["on"]
    assert sp.same_day_guard({"picks": {}})["on"] and sp.same_day_guard({"picks": {}})["void_rate"] is None
    assert sp.same_day_guard(_used(10))["by_week"] == [{"week": "2027-01-04", "picks": 10, "priced": 5, "void": 0}]
