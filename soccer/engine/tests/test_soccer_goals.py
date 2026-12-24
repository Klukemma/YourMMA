"""The first goal and the likeliest scorers: ESPN's summaries read and
stored (espn_goals), the forecasts (soccer_goals), the join to
football-data.co.uk (experiments/goals_data) and what the predict run puts
on a card - only where a registered test passed."""
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import espn_goals as eg
import soccer_goals as sg
import soccer_scores as ssc
from experiments import goals_data as gd

FEEDS = Path(__file__).resolve().parent / "fixtures" / "feeds"


def _board(name):
    return json.loads(gzip.decompress((FEEDS / name).read_bytes()))


def _goals(e):
    r = eg.eh.parse_event(e, "eng.1", "x")
    comp = e["competitions"][0]
    goals, ok = eg.goals_of(eg.scoring_plays({"header": {"competitions": [comp]}}), r["home_id"], r["away_id"],
                            r["hg"], r["ag"])
    return r, goals, ok


# ----------------------------------------------------------------- reading ESPN

def test_the_scoring_plays_of_every_recorded_final_add_up_to_its_score():
    n = 0
    for path in sorted(FEEDS.glob("espn_*_board_2*.json.gz")):
        for e in _board(path.name)["events"]:
            r = eg.eh.parse_event(e, "x", "x")
            if not r or not eg._final(r):
                continue
            _, goals, ok = _goals(e)
            assert ok, (path.name, r["home"], r["away"])
            n += 1
    assert n >= 40


def test_an_own_goal_counts_for_the_side_it_counts_for_and_the_first_goal_is_read_in_time_order():
    events = {e["competitions"][0]["competitors"][0]["team"]["displayName"]: e
              for e in _board("espn_E0_board_20261025.json.gz")["events"]}
    liv = next(e for e in events.values() if "Liverpool" in json.dumps(e["competitions"][0]["competitors"]))
    r, goals, ok = _goals(liv)
    assert ok and goals[0]["own"] and goals[0]["for"] == r["home_id"]
    row = dict(r, goals=eg.encode_goals(goals), goals_ok=ok)
    assert eg.first_goal(row) == "home"
    nil = next(e for e in events.values() if "Sunderland" in json.dumps(e["competitions"][0]["competitors"]))
    r, goals, ok = _goals(nil)
    assert ok and goals == [] and eg.first_goal(dict(r, goals="", goals_ok=True)) == "none"
    # a row whose plays did not add up has no first goal
    assert eg.first_goal(dict(r, goals="", goals_ok=False)) is None


def test_an_own_goal_filed_under_the_scorers_club_is_turned_round_only_when_that_adds_up():
    plays = [{"sec": 600.0, "minute": "10", "team": "A", "athlete": "a9", "own": True, "pen": False, "i": 0},
             {"sec": 1200.0, "minute": "20", "team": "A", "athlete": "a7", "own": False, "pen": True, "i": 1}]
    goals, ok = eg.goals_of(plays, "A", "B", 1, 1)
    assert ok and [g["for"] for g in goals] == ["B", "A"]
    goals, ok = eg.goals_of(plays, "A", "B", 2, 0)
    assert ok and [g["for"] for g in goals] == ["A", "A"]
    _, ok = eg.goals_of(plays, "A", "B", 3, 0)
    assert not ok
    back = eg.decode_goals(eg.encode_goals(eg.goals_of(plays, "A", "B", 1, 1)[0]))
    assert [(g["team"], g["athlete"], g["own"], g["pen"], g["minute"]) for g in back] == [
        ("B", "a9", True, False, "10"), ("A", "a7", False, True, "20")]


def _summary():
    """A summary in ESPN's shapes: header details as the scoreboard's, and
    rosters with starters, a substitution each way, a red card and a bench
    player who never came on."""
    def player(aid, start, pos, sub_in=False, sub_out=False, subs=()):
        return {"athlete": {"id": aid, "displayName": f"P{aid}"}, "starter": start, "subbedIn": sub_in,
                "subbedOut": sub_out, "position": {"abbreviation": pos},
                "plays": [{"substitution": True, "clock": {"displayValue": f"{m}'"}} for m in subs]}
    details = [
        {"scoringPlay": True, "team": {"id": "1"}, "clock": {"displayValue": "12'", "value": 700.0},
         "athletesInvolved": [{"id": "9"}], "ownGoal": False, "penaltyKick": False, "shootout": False},
        {"redCard": True, "team": {"id": "2"}, "clock": {"displayValue": "50'", "value": 2990.0},
         "athletesInvolved": [{"id": "25"}]},
        {"scoringPlay": True, "team": {"id": "1"}, "clock": {"displayValue": "90'+2'", "value": 5400.0},
         "athletesInvolved": [{"id": "14"}], "ownGoal": False, "penaltyKick": True, "shootout": False},
    ]
    return {"header": {"competitions": [{"details": details}]},
            "rosters": [{"team": {"id": "1"}, "roster": [player("9", True, "F", sub_out=True, subs=[70]),
                                                         player("14", False, "AM", sub_in=True, subs=[70]),
                                                         player("10", True, "CD-L"), player("30", False, "G")]},
                        {"team": {"id": "2"}, "roster": [player("25", True, "CM"), player("21", True, "G")]}]}


def test_a_summary_gives_who_took_the_field_for_how_long_and_his_goals():
    upd, rows, names = eg.parse_summary(_summary(), {"home_id": "1", "away_id": "2", "hg": 2, "ag": 0})
    assert upd["goals_ok"] is True
    by = {r["athlete_id"]: r for r in rows}
    assert set(by) == {"9", "14", "10", "25", "21"}                 # the unused keeper is not a row
    assert (by["9"]["start"], by["9"]["on"], by["9"]["off"], by["9"]["goals"]) == (1, 0, 70, 1)
    assert (by["14"]["start"], by["14"]["on"], by["14"]["off"], by["14"]["goals"]) == (0, 70, None, 1)
    assert by["25"]["off"] == 50 and by["10"]["off"] is None
    assert names["14"] == "P14"
    assert [g["minute"] for g in eg.decode_goals(upd["goals"])] == ["12", "90+2"]


class _Fetch:
    """ESPN, made up: one league of two clubs, a past season and the one in play."""
    def __init__(self):
        self.asked = []

    def __call__(self, url):
        self.asked.append(url)
        if url.endswith("/teams"):
            return 200, json.dumps({"sports": [{"leagues": [{"teams": [{"team": {"id": "1"}}, {"team": {"id": "2"}}]}]}]}).encode()
        if "schedule" in url:
            year = int(url.split("season=")[1])
            ev = []
            for k, day in enumerate(("10-01", "11-01")):
                ev.append({"id": f"{year}{k}", "season": {"year": year}, "competitions": [{
                    "date": f"{year}-{day}T15:00Z",
                    "status": {"type": {"name": "STATUS_FULL_TIME", "state": "post", "completed": True}},
                    "competitors": [{"homeAway": "home", "team": {"id": "1", "displayName": "One"}, "score": "2"},
                                    {"homeAway": "away", "team": {"id": "2", "displayName": "Two"}, "score": "0"}]}]})
            return 200, json.dumps({"events": ev}).encode()
        if "summary" in url:
            return 200, json.dumps(_summary()).encode()
        return 404, b""


def test_the_sync_writes_each_season_and_never_asks_a_complete_one_again(tmp_path):
    fetch = _Fetch()
    today = pd.Timestamp("2026-12-20").date()
    idx = eg.sync(only=["E0"], fetch=fetch, root=tmp_path, today=today, pause=0, log=lambda *a: None)
    assert idx["eng.1"]["2026"]["complete"] is False                # the season in play
    assert idx["eng.1"]["2025"]["complete"] is True and idx["eng.1"]["2025"]["summaries"] == 2
    ms = eg.read_matches("eng.1", 2025, tmp_path)
    assert len(ms) == 2 and all(m["goals_ok"] == "True" for m in ms)
    assert len(eg.read_players("eng.1", 2025, tmp_path)) == 10 and eg.read_names("eng.1", tmp_path)["9"] == "P9"
    first = len(fetch.asked)
    eg.sync(only=["E0"], fetch=fetch, root=tmp_path, today=today, pause=0, log=lambda *a: None)
    again = fetch.asked[first:]
    assert not any("season=2025" in u or "season=2019" in u for u in again)
    assert not any("summary" in u for u in again)                  # every final of 2026 has its summary already
    assert all("lines-probe/1.0" == eg.UA["User-Agent"] for _ in [0])


def test_the_predict_runs_refresh_reads_the_feeds_new_finals_only(tmp_path):
    feed = tmp_path / "feed.json"
    feed.write_text(json.dumps({"rows": [
        {"source": "espn", "status": "final", "league": "E0", "season": 2026, "source_id": "777"},
        {"source": "espn", "status": "scheduled", "league": "E0", "season": 2026, "source_id": "778"},
        {"source": "espn", "status": "final", "league": "E2", "season": 2026, "source_id": "779"}]}))
    summary = dict(_summary(), header={"competitions": [dict(_summary()["header"]["competitions"][0], date="2026-12-20T15:00Z",
        status={"type": {"name": "STATUS_FULL_TIME", "state": "post", "completed": True}},
        competitors=[{"homeAway": "home", "team": {"id": "1", "displayName": "One"}, "score": "2"},
                     {"homeAway": "away", "team": {"id": "2", "displayName": "Two"}, "score": "0"}])]})
    asked = []

    def fetch(url):
        asked.append(url)
        return 200, json.dumps(summary).encode()
    assert eg.refresh(feed, fetch=fetch, root=tmp_path, pause=0, log=lambda *a: None) == 1
    assert asked == [eg.SUMMARY.format(slug="eng.1", event="777")]
    assert [m["event_id"] for m in eg.read_matches("eng.1", 2026, tmp_path)] == ["777"]
    assert eg.refresh(feed, fetch=fetch, root=tmp_path, pause=0, log=lambda *a: None) == 0


# ----------------------------------------------------------------- the forecasts

def test_the_first_goal_splits_the_matrix_by_the_two_rates_and_no_goal_is_its_nil_nil():
    lam, nu, rho = np.array([1.6, 1.2]), np.array([0.9, 1.2]), np.array([-0.05, -0.05])
    mats = ssc.dc_matrix(lam, nu, rho)
    f = sg.first_goal(mats, lam, nu)
    assert np.allclose(f.sum(axis=1), 1)
    assert np.allclose(f[:, 2], mats[:, 0, 0])
    assert f[0, 0] / f[0, 1] == pytest.approx(1.6 / 0.9) and f[1, 0] == pytest.approx(f[1, 1])
    # independent Poissons without the correction: the textbook formula
    plain = ssc.dc_matrix(1.5, 1.0, 0.0)
    want = 1.5 / 2.5 * (1 - math.exp(-2.5))
    assert sg.first_goal(plain, 1.5, 1.0)[0, 0] == pytest.approx(want, abs=1e-6)
    assert np.isnan(sg.first_goal(mats[:1], [np.nan], [1.0])).all()


def _club(days, apps, goals):
    return [{"kickoff": f"{d}T15:00:00Z", "day": d, "event_id": str(k), "goals": goals[k], "apps": apps[k]}
            for k, d in enumerate(days)]


def test_a_candidate_comes_from_the_last_three_matches_before_the_day_and_his_share_is_of_goals_while_on():
    days = ["2026-08-01", "2026-08-08", "2026-08-15", "2026-08-22", "2026-08-29", "2026-09-05"]
    apps = [{"a": (0, 90, 1, "F"), "b": (0, 60, 0, "CM"), "old": (0, 90, 0, "CD")}] * 2 + \
           [{"a": (0, 90, 0, "F"), "b": (0, 60, 1, "CM")}] * 3 + [{"a": (0, 90, 2, "F"), "new": (0, 90, 1, "CD")}]
    goals = [[30], [80], [10], [20], [40], [5, 50, 85]]
    club = _club(days, apps, goals)
    hist = sg.history_before(club, "2026-09-05")
    assert [r["day"] for r in hist] == days[:5]                    # the day's own match never counts
    c = sg.candidates(hist)
    assert set(c) == {"a", "b"}                                    # "old" last played 4 matches back
    assert (c["a"]["n"], c["a"]["g"], c["a"]["g_on"], c["a"]["a"], c["a"]["pos"]) == (5, 2, 5, 2, "F")
    # b was off at 60: the 80th-minute goal is not his club's goal while on; his own count
    assert (c["b"]["g"], c["b"]["g_on"], c["b"]["minutes"]) == (3, 4, pytest.approx(60 / 90))
    shares = {"F": 0.3, "M": 0.15, "D": 0.05, "G": 0.0, "U": 0.12}
    ch = sg.chances(c["a"], 1.5, shares)
    share = (2 + 5 * 0.3) / (5 + 5)
    assert ch["share"] == pytest.approx(1 - math.exp(-share * 1.5 * 1.0))
    assert ch["raw"] == pytest.approx(2.5 / 6) and ch["position"] == pytest.approx(1 - math.exp(-0.3 * 1.5))
    top = sg.likeliest(club, "2026-09-05", 1.5, {"a": "Ann"}, shares=shares)
    assert [r["id"] for r in top] == ["a", "b"] and top[0]["name"] == "Ann" and top[1]["name"] is None
    assert sg.likeliest(club[:4], "2026-09-05", 1.5, {}, shares=shares) is None  # fewer than MIN_HISTORY
    with pytest.raises(ValueError):
        sg.chances(c["a"], 1.5, {})


def test_position_groups_read_espns_line_up_places():
    assert [sg.position_group(p) for p in ("CD-L", "LB", "AM-R", "DM", "F", "CF-R", "G", "SUB", "", None)] == \
        ["D", "D", "M", "M", "F", "F", "G", "U", "U", "U"]
    assert [sg.position_group(p) for p in ("Goalkeeper", "Center Defender", "Left Back", "Attacking Midfielder",
                                           "Forward", "Substitute")] == ["G", "D", "D", "M", "F", "U"]


def test_club_matches_keep_only_matches_whose_goals_add_up_and_that_have_line_ups():
    ms = [{"event_id": "1", "league": "E0", "kickoff_utc": "2026-08-01T15:00Z", "home_id": "1", "away_id": "2",
           "goals": "700|12|1|9|;5400|90+2|1|14|p", "goals_ok": "True"},
          {"event_id": "2", "league": "E0", "kickoff_utc": "2026-08-08T15:00Z", "home_id": "2", "away_id": "1",
           "goals": "", "goals_ok": "False"}]
    ps = [{"event_id": "1", "team_id": "1", "athlete_id": "9", "pos": "F", "start": "1", "on": "0", "off": "70",
           "goals": "1"}, {"event_id": "2", "team_id": "1", "athlete_id": "9", "pos": "F", "start": "1", "on": "0",
                           "off": "", "goals": "0"}]
    clubs = sg.club_matches(ms, ps, eg.decode_goals)
    assert list(clubs) == [("E0", "1")] and len(clubs[("E0", "1")]) == 1
    r = clubs[("E0", "1")][0]
    assert r["goals"] == [12, 90] and r["apps"]["9"] == (0, 70, 1, "F")
    assert sg.position_shares(clubs) == {"F": 1.0, "U": 1.0}


# ----------------------------------------------------------------- the join and the interval

def test_the_join_maps_a_club_by_its_matches_and_never_against_the_table():
    days = pd.date_range("2024-08-10", periods=8, freq="7D")
    fd = pd.DataFrame({"league": "E0", "season": 2024, "kickoff": days + pd.Timedelta(hours=15),
                       "home": ["Luton", "Arsenal"] * 4, "away": ["Arsenal", "Luton"] * 4,
                       "hg": [1, 2, 0, 3, 1, 2, 0, 3], "ag": [0, 1, 2, 0, 1, 1, 0, 2]})
    espn = pd.DataFrame({"league": "E0", "season": 2024, "event_id": [str(k) for k in range(8)],
                         "day": days.strftime("%Y-%m-%d"), "home_id": ["301", "359"] * 4,
                         "away_id": ["359", "301"] * 4, "hg": fd["hg"], "ag": fd["ag"]})
    assert gd.club_map(espn, fd, {"359": "Arsenal"}) == {"359": "Arsenal", "301": "Luton"}
    joined, rep = gd.join(espn, fd, ["E0"])
    assert rep["E0"]["joined"] == 8 and list(joined["fd"]) == list(fd.index)
    bad = espn.copy()
    bad.loc[0, "hg"] = 5
    joined, rep = gd.join(bad, fd, ["E0"])
    assert rep["E0"]["joined"] == 7 and rep["E0"]["score_differs"] == 1


def test_the_bootstrap_interval_resamples_whole_weeks():
    rng = np.random.default_rng(1)
    d = rng.normal(-0.01, 0.1, 4000)
    w = np.repeat(np.arange(200), 20)
    b = gd.bootstrap(d, w)
    assert b["n"] == 4000 and b["weeks"] == 200 and b["lo"] < b["mean"] < b["hi"]
    assert b["hi"] - b["lo"] == pytest.approx(b["hi_se"] - b["lo_se"], rel=0.15)
    assert gd.bootstrap(d, w) == b                                  # seeded: one answer


# ----------------------------------------------------------------- what the run ships

def _result_files(tmp_path, k=True, m=False, scorers=None):
    arm = lambda ok: {"passed": ok, "n": 9000, "log_loss": 0.85, "log_loss_constant": 0.91, "mean": -0.06,
                      "lo": -0.07, "hi": -0.05 if ok else 0.01}
    (tmp_path / "fg.json").write_text(json.dumps({"verdict": {"K": "PASS" if k else "FAIL", "M": "PASS" if m else "FAIL"},
                                                  "arms": {"K": arm(k), "M": arm(m)}, "generated": "2026-12-24T00:00:00Z"}))
    if scorers:
        (tmp_path / "sc.json").write_text(json.dumps(scorers))
    return {"first": tmp_path / "fg.json", "scorers": tmp_path / "sc.json"}


def test_a_card_gets_a_first_goal_only_from_a_matrix_whose_arm_passed_and_never_once_locked(tmp_path):
    frame = pd.DataFrame({"match_id": ["a", "b", "c", "d"]}, index=[10, 11, 12, 13])
    lam, nu = np.array([1.5, 1.2, 1.4, 1.0]), np.array([1.0, 1.2, 0.8, 1.0])
    mats = ssc.dc_matrix(lam, nu, -0.05)
    info = pd.DataFrame({"source": ["market", "model", "market", "market"], "lam": lam, "nu": nu}, index=frame.index)
    entries = [{"match_id": "a", "league": "E0", "season": 2026}, {"match_id": "b", "league": "SP1", "season": 2026},
               {"match_id": "c", "league": "E0", "season": 2026, "locked": True},
               {"match_id": "d", "league": "E2", "season": 2026}]
    out = sg.attach(entries, frame, (frame.index, mats, info), results=_result_files(tmp_path), log=lambda *a: None)
    assert out["first_goal"]["arms"]["K"]["passed"] and out["scorers"] == {"missing_reason": "the test has not been run"}
    fg = entries[0]["first_goal"]
    assert fg["source"] == "market" and fg["none"] == pytest.approx(mats[0, 0, 0])
    assert fg["home"] + fg["away"] + fg["none"] == pytest.approx(1)
    assert all("first_goal" not in e for e in entries[1:])          # M failed; locked; a league not measured
    assert all("scorers" not in e for e in entries)


def test_without_result_files_nothing_is_added_and_the_reason_is_said(tmp_path):
    entries = [{"match_id": "a", "league": "E0", "season": 2026}]
    frame = pd.DataFrame({"match_id": ["a"]}, index=[1])
    info = pd.DataFrame({"source": ["market"], "lam": [1.3], "nu": [1.1]}, index=frame.index)
    out = sg.attach(entries, frame, (frame.index, ssc.dc_matrix(1.3, 1.1, -0.05), info),
                    results={"first": tmp_path / "none.json", "scorers": tmp_path / "none2.json"}, log=lambda *a: None)
    assert out == {"first_goal": {"missing_reason": "the test has not been run"},
                   "scorers": {"missing_reason": "the test has not been run"}}
    assert entries == [{"match_id": "a", "league": "E0", "season": 2026}]


# ----------------------------------------------------------------- the app

APP = Path(__file__).resolve().parents[2] / "app" / "app.js"


def _render(expr, m, d):
    import subprocess
    js = APP.read_text()
    body = js[js.index("// First goal and likeliest scorers: begin"):js.index("// First goal and likeliest scorers: end")]
    harness = """
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const pct = (x, d = 0) => (x == null ? "—" : `${(x * 100).toFixed(d)}%`);
const num = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d));
const fold = (t, extra = "") => `<details><summary>${t}</summary>${extra}</details>`;
""" + body + """
const m = %s, d = %s;
process.stdout.write(%s);
""" % (json.dumps(m), json.dumps(d), expr)
    out = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_the_card_prints_the_first_goal_and_the_scorers_with_the_measured_numbers_from_the_file():
    m = {"home": {"code": "ARS", "name": "Arsenal"}, "away": {"code": "TOT", "name": "Tottenham"},
         "first_goal": {"home": 0.512, "away": 0.401, "none": 0.087, "source": "market"},
         "scorers": {"home": [{"id": "1", "name": "Saka", "p": 0.3712, "goals": 9, "apps": 30}], "away": None}}
    d = {"goals_measured": {
        "first_goal": {"seasons": "2020-21 to 2025-26", "leagues": ["E0", "SP1", "I1", "D1", "F1"],
                       "arms": {"K": {"passed": True, "n": 10987, "log_loss": 0.8571, "log_loss_constant": 0.9133,
                                      "in_the_large": {"home": {"mean_p": 0.47, "observed": 0.46}}}}},
        "scorers": {"seasons": "2021-22 to 2025-26", "rows": 123456, "log_loss": {"share": 0.4011, "raw": 0.4123,
                                                                                   "position": 0.4234},
                    "listed_top3": {"share_played": 0.83, "observed": 0.31, "mean_p": 0.3}}}}
    line = _render("firstGoalLine(m)", m, d)
    assert "First goal: ARS 51% · TOT 40% · no goal 9%" in line
    panel = _render("goalsWhoPanel(m, d)", m, d)
    for got in ("51.2%", "40.1%", "8.7%", "10,987 matches", "0.857", "0.913", "2020-21 to 2025-26", "5 leagues",
                "said 47.0%, happened 46.0%", "Saka", "37%", "9 in 30", "123,456 player-matches", "0.401", "0.412",
                "0.423", "took the field 83%", "31% scored (said 30%)", "if he plays",
                "not enough of its matches on file"):
        assert got in panel, got
    assert _render("goalsWhoPanel(m, d)", {"home": m["home"], "away": m["away"]}, d) == ""
    assert _render("firstGoalLine(m)", {"home": m["home"], "away": m["away"]}, d) == ""
    # the scorers test failed: no list, the record from the file and why none is listed
    d["goals_measured"]["scorers"].update(verdict="FAIL", passed=False)
    failed = _render("goalsWhoPanel(m, d)", dict(m, scorers=None), d)
    for got in ("none listed: their pre-registered test failed (FAIL", "123,456 player-matches", "0.423"):
        assert got in failed, got
    assert "Saka" not in failed and "if he plays" not in failed


def test_a_substitution_filed_with_its_own_clock_is_read_too():
    s = _summary()
    s["rosters"][0]["roster"][0].update(subbedOut={"didSub": True, "clock": {"displayValue": "64'"}}, plays=[])
    s["rosters"][0]["roster"][1].update(subbedIn={"didSub": True, "clock": {"displayValue": "64'"}},
                                        subbedOut={"didSub": False}, plays=[])
    _, rows, _ = eg.parse_summary(s, {"home_id": "1", "away_id": "2", "hg": 2, "ag": 0})
    by = {r["athlete_id"]: r for r in rows}
    assert (by["9"]["on"], by["9"]["off"]) == (0, 64) and (by["14"]["on"], by["14"]["off"]) == (64, None)


def test_espns_recorded_summaries_give_line_ups_and_scoring_plays_that_add_up():
    """The probe's answers (tests/fixtures/feeds/goals/, 2019 and 2026):
    every summary's plays add up to its score, 22 starters, every
    substitute's minute on and every substituted starter's minute off."""
    paths = sorted((FEEDS / "goals").glob("*_summary_*.json.gz"))
    assert len(paths) >= 7
    for path in paths:
        s = json.loads(gzip.decompress(path.read_bytes()))
        sides = {c["homeAway"]: c for c in s["header"]["competitions"][0]["competitors"]}
        m = {"home_id": sides["home"]["team"]["id"], "away_id": sides["away"]["team"]["id"],
             "hg": sides["home"]["score"], "ag": sides["away"]["score"]}
        upd, rows, names = eg.parse_summary(s, m)
        assert upd["goals_ok"] is True, path.name
        assert sum(r["start"] for r in rows) == 22, path.name
        assert all(r["on"] is not None and (r["start"] or r["on"] > 0) for r in rows), path.name
        assert sum(r["goals"] + r["og"] for r in rows) == int(m["hg"]) + int(m["ag"]), path.name
        assert all(names[r["athlete_id"]] for r in rows)
        known = [sg.position_group(r["pos"]) for r in rows if r["start"]]
        assert known.count("G") == 2 and "U" not in known, (path.name, [r["pos"] for r in rows if r["start"]])


# ----------------------------------------------------------------- the judges, on made-up rows

def _days(n, rng):
    return pd.Timestamp("2021-08-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")


def test_the_first_goal_judge_scores_every_arm_against_the_constant_and_writes_plain_json():
    from experiments import first_goal_test as fgt
    rng = np.random.default_rng(1)
    n = 3200
    rows = pd.DataFrame({"league": rng.choice(fgt.LEAGUES, n), "season": rng.choice(fgt.SEASONS, n),
                         "day": _days(n, rng), "first": rng.choice(sg.OUTCOMES, n, p=[0.5, 0.42, 0.08])})
    truth = {"home": 0.5, "away": 0.42, "none": 0.08}
    for name, tilt in (("C", 0.0), ("K", 0.0), ("M", 0.2)):
        p = np.array([[truth[o] for o in sg.OUTCOMES]] * n)
        p[:, 0] += tilt
        p /= p.sum(axis=1, keepdims=True)
        for j, o in enumerate(sg.OUTCOMES):
            rows[f"{name}_{o}"] = p[:, j]
    r = fgt.judge(fgt.judged(rows), {"E0": {"espn": 1}}, {"E0 2021": {"finals": 1}})
    json.loads(json.dumps(r, default=float))
    assert r["arms"]["K"]["n"] == n and abs(r["arms"]["K"]["mean"]) < 1e-12
    assert r["verdict"] == {"K": "FAIL", "M": "FAIL"}          # equal to the constant, and worse
    assert r["arms"]["M"]["mean"] > 0
    assert {e["kind"] for e in r["registry"]} == {"soccer first goal log loss"}
    assert sum(b["rows"] for b in r["calibration"]["K"]["home"]["bins"]) == n


def test_the_scorers_judge_counts_only_who_played_and_writes_plain_json():
    from experiments import scorers_test as sct
    rng = np.random.default_rng(2)
    n = 12000
    p = rng.uniform(0.01, 0.6, n)
    played = rng.uniform(size=n) < 0.9
    y = rng.uniform(size=n) < p
    rows = pd.DataFrame({"league": rng.choice(sct.LEAGUES, n), "season": rng.choice(sct.SEASONS, n),
                         "day": _days(n, rng), "played": played, "top": rng.uniform(size=n) < 0.2,
                         "y": [bool(v) if pl else None for v, pl in zip(y, played)],
                         "share": p, "raw": np.full(n, 0.12), "position": np.clip(p * 0.5 + 0.06, 0, 1)})
    r = sct.judge(rows, {"E0": {"espn": 1}})
    json.loads(json.dumps(r, default=float))
    assert r["rows"] == int(played.sum()) and r["candidates_not_played"] == int((~played).sum())
    assert r["verdict"] == "PASS"                              # the true chance beats both yardsticks
    assert r["listed_top3"]["took_the_field"] <= r["listed_top3"]["listed"]
    assert sum(b["rows"] for b in r["calibration"]["bins"]) == r["rows"]


# ----------------------------------------------------------------- the second plan (scorers_v2_test, passed)

def _v2_result(kappa=20, half_life=730):
    return {"verdict": "PASS", "rows": 149960, "plan_registered_at": "2026-12-24T17:14:00Z",
            "generated": "2026-12-24T17:40:00Z",
            "chosen": {"kappa": kappa, "half_life": half_life, "penalties_apart": False, "a": -0.2, "b": 0.9},
            "warm_priors": {"m_pos": {"D": 0.03, "F": 0.24, "G": 0.0004, "M": 0.08, "U": 0.09},
                            "n_pos": {"D": 0.028, "F": 0.21, "G": 0.0003, "M": 0.074, "U": 0.079}, "pi": 0.1},
            "log_loss": {"candidate": 0.2527, "position": 0.2593, "position_recal": 0.2585, "share_v1": 0.2609},
            "differences": {"candidate_minus_position": {"mean": -0.0067, "lo": -0.0073, "hi": -0.006}},
            "listed_top3": {"share_played": 0.836, "observed": 0.2145, "mean_p": 0.2055}}


def _club_list(n=8):
    """A club's matches: striker 9 scores in every other match, a defender
    never; both play 90 minutes."""
    out = []
    for i in range(n):
        day = f"2026-10-{i + 1:02d}"
        g = 1 if i % 2 == 0 else 0
        out.append({"kickoff": day + "T15:00:00Z", "day": day, "event_id": f"e{i}", "goals": [30] * g,
                    "apps": {"9": (0, 90, g, "F"), "4": (0, 90, 0, "D")}})
    return out


def test_the_second_plan_lists_by_its_own_measured_forecast_and_reads_its_constants_from_the_result():
    from experiments import scorers_v2_test as sv2
    lst = _club_list()
    lam_of = {(r["event_id"], "100"): 1.5 for r in lst}
    tl = sv2.timelines({("E0", "100"): lst}, lam_of, {})
    res = _v2_result()
    got = sg.v2_side(lst, "2026-10-20", 1.4, tl, {}, {}, "100", res, {"9": "Striker", "4": "Back"})
    assert [x["id"] for x in got] == ["9", "4"] and got[0]["name"] == "Striker" and got[0]["goals"] == 4
    # the striker's chance, by hand: 4 goals over 8 x 1.5 expected club goals, each weighted by its age
    w = [0.5 ** ((sv2._day_num("2026-10-20") - sv2._day_num(r["day"])) / 730) for r in lst]
    G = sum(wi * (1 if i % 2 == 0 else 0) for i, wi in enumerate(w))
    X = sum(wi * 1.5 for wi in w)
    r = (G + 20 * 0.24) / (X + 20)
    p = 1 - math.exp(-r * 1.4 * 1.0)
    z = math.log(p / (1 - p))
    assert got[0]["p"] == pytest.approx(1 / (1 + math.exp(-(-0.2 + 0.9 * z))), abs=1e-4)
    # too few earlier matches, or no expected goals: no list
    assert sg.v2_side(lst, "2026-10-03", 1.4, tl, {}, {}, "100", res, {}) is None
    assert sg.v2_side(lst, "2026-10-20", float("nan"), tl, {}, {}, "100", res, {}) is None


def test_the_second_plans_result_replaces_the_scorers_block_and_keeps_the_first_plans_record(tmp_path):
    first = {"verdict": "FAIL", "rows": 251530, "log_loss": {"share": 0.2599, "raw": 0.2722, "position": 0.2584}}
    (tmp_path / "sc.json").write_text(json.dumps(first))
    (tmp_path / "sc2.json").write_text(json.dumps(_v2_result()))
    out = sg.measured(first=tmp_path / "none.json", scorers=tmp_path / "sc.json", scorers_v2=tmp_path / "sc2.json")
    s = out["scorers"]
    assert s["plan"] == 2 and s["passed"] and s["method"] == {"kappa": 20, "half_life": 730, "penalties_apart": False}
    assert s["seasons"] == "2023-24 to 2025-26" and s["first_plan"]["verdict"] == "FAIL"
    assert s["first_plan"]["log_loss"]["position"] == 0.2584
    # with no second result the first plan's block is as before
    out = sg.measured(first=tmp_path / "none.json", scorers=tmp_path / "sc.json", scorers_v2=tmp_path / "none2.json")
    assert out["scorers"]["verdict"] == "FAIL" and "plan" not in out["scorers"]


def test_the_card_front_names_each_clubs_likeliest_scorer_and_the_panel_prints_the_second_plans_record():
    m = {"home": {"code": "ARS", "name": "Arsenal"}, "away": {"code": "TOT", "name": "Tottenham"},
         "scorers": {"home": [{"id": "1", "name": "Saka", "p": 0.3712, "goals": 9, "apps": 30}],
                     "away": [{"id": "2", "name": "Son", "p": 0.301, "goals": 7, "apps": 28}]}}
    block = sg._scorers_v2_block(_v2_result(), {"verdict": "FAIL"})
    d = {"goals_measured": {"scorers": block}}
    line = _render("scorersLine(m)", m, d)
    assert "Likeliest to score: Saka (ARS) 37% · Son (TOT) 30%" in line and "if he plays" in line
    panel = _render("goalsWhoPanel(m, d)", m, d)
    for got in ("149,960 player-matches", "0.2527", "0.2593", "recalibrated", "0.2585", "took the field 84%",
                "21% scored (said 21%)", "half-life 730 days", "2023-24 to 2025-26", "Saka", "9 in 30"):
        assert got in panel, got
    assert _render("scorersLine(m)", {"home": m["home"], "away": m["away"]}, d) == ""
