"""F1-01: the kickoff-timed dispatcher - its targets, its dedupe, its one
retry, its parlays follow-up, the soccer posting watch and the credit gate."""
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import dispatcher as dp  # noqa: E402

UTC = timezone.utc
NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
WEEK = {"games": [{"kickoff": k, "status": s} for k, s in (
    ("2026-12-27T18:00:00Z", "upcoming"), ("2026-12-27T18:00:00Z", "upcoming"),
    ("2026-12-27T21:05:00Z", "upcoming"), ("2026-12-27T21:25:00Z", "upcoming"),
    ("2026-12-28T01:20:00Z", "upcoming"), ("2026-12-27T01:00:00Z", "final"))]}
PLAN = {"surplus": 120}


class FakeActions:
    def __init__(self):
        self.runs, self.dispatched, self.next_id = {}, [], 100

    def add(self, workflow, created, event="schedule", status="completed", conclusion="success"):
        self.next_id += 1
        self.runs[self.next_id] = {"id": self.next_id, "workflow": workflow, "created_at": dp.stamp(created),
                                   "event": event, "status": status, "conclusion": conclusion}
        return self.next_id

    def runs_since(self, workflow, since):
        return [r for r in self.runs.values() if r["workflow"] == workflow
                and dp.stamp(since) <= r["created_at"] <= dp.stamp(self.clock)]

    def dispatch(self, workflow, inputs):
        self.dispatched.append((workflow, inputs))
        self.add(workflow, self.clock, event="workflow_dispatch", status="queued", conclusion=None)
        return True

    def run(self, run_id):
        return self.runs[run_id]


def _run(d, actions, start, minutes, every=1):
    t = start
    while t <= start + timedelta(minutes=minutes):
        actions.clock = t
        d.step(t)
        t += timedelta(minutes=every)


def test_each_kickoff_window_gets_one_run_eighty_minutes_before_it():
    targets = dp.nfl_targets(WEEK, NOW)
    assert [(dp.stamp(t["at"]), t["games"]) for t in targets] == [
        ("2026-12-27T16:40:00Z", 1),          # the 1pm games
        ("2026-12-27T19:45:00Z", 2),          # 4:05 and 4:25 share a run
        ("2026-12-28T00:00:00Z", 1)]          # Sunday night
    assert dp.nfl_targets(WEEK, datetime(2026, 12, 27, 17, 30, tzinfo=UTC))[0]["games"] == 2   # 1pm's is past
    card = {"event": {"first_start": "2027-01-10T23:00:00Z"}}
    (u,) = dp.ufc_targets(card, NOW)
    assert dp.stamp(u["at"]) == "2027-01-10T21:40:00Z" and u["workflow"] == "update-dataset.yml"


def test_a_paid_refresh_is_asked_only_while_the_surplus_covers_it():
    nfl, ufc = {"workflow": "nfl.yml", "matches": 5}, {"workflow": "update-dataset.yml"}
    assert dp.inputs_for(nfl, {"surplus": 8}) == {"mode": "predict", "refresh_lines": "true", "final_td": "true"}
    # F1-02: the window's TD prices only while the surplus covers the lines and them.
    assert dp.inputs_for(nfl, {"surplus": 7.9}) == {"mode": "predict", "refresh_lines": "true", "final_td": "false"}
    assert dp.inputs_for(nfl, {"surplus": 2.9}) == {"mode": "predict", "refresh_lines": "false", "final_td": "false"}
    assert dp.inputs_for(nfl, None)["refresh_lines"] == "false"           # no plan: nothing paid
    assert dp.inputs_for(ufc, {"surplus": 1}) == {"mode": "predict", "refresh_odds": "true"}


def test_a_window_counts_the_games_its_final_run_would_price():
    """F1-02: `matches` - the games within FINAL_TD_HOURS of the window's
    first kickoff: at least the ones nfl_odds' final run (LEAD before it)
    buys, so the surplus check never under-counts - and the two engines
    agree on that span."""
    sys.path.insert(0, str(ROOT / "nfl" / "engine"))
    import nfl_odds
    assert dp.FINAL_TD_HOURS == nfl_odds.FINAL_TD_HOURS
    week = {"games": [{"status": "upcoming", "kickoff": k} for k in
                      ["2026-12-27T18:00:00Z"] * 9 + ["2026-12-27T18:30:00Z"] + ["2026-12-27T21:05:00Z"] * 2]}
    first, second = dp.nfl_targets(week, NOW)
    assert first["matches"] == 10 and second["matches"] == 2


def test_a_target_is_dispatched_once_skipped_when_covered_and_missed_when_too_late():
    actions, logs = FakeActions(), []
    targets = dp.nfl_targets(WEEK, NOW)
    actions.add("nfl.yml", datetime(2026, 12, 27, 19, 20, tzinfo=UTC))     # a cron run covers 4pm's
    d = dp.Dispatcher(actions, targets, PLAN, log=logs.append)
    _run(d, actions, NOW, 9 * 60)        # until 21:00: the night game not yet due
    assert [w for w, _ in actions.dispatched].count("nfl.yml") == 1         # the 1pm window only
    assert any(l.startswith("skip NFL window 2026-12-27T21:05:00Z") for l in logs)
    late = dp.Dispatcher(FakeActions(), dp.nfl_targets(WEEK, NOW), PLAN, log=(missed := []).append)
    late.actions.clock = NOW
    late.step(datetime(2026, 12, 27, 17, 30, tzinfo=UTC))                   # 50 min after 16:40
    assert late.actions.dispatched == [] and missed[0].startswith("missed NFL window 2026-12-27T18:00:00Z")


def test_a_cancelled_run_is_dispatched_again_once_and_parlays_follows_a_success():
    actions, logs = FakeActions(), []
    target = dp.nfl_targets(WEEK, NOW)[:1]
    d = dp.Dispatcher(actions, target, PLAN, log=logs.append)
    start = target[0]["at"]
    actions.clock = start
    d.step(start)
    (first,) = [r for r in actions.runs.values() if r["event"] == "workflow_dispatch"]
    first.update(status="completed", conclusion="cancelled")
    _run(d, actions, start + timedelta(minutes=1), 2)
    dispatched = [r for r in actions.runs.values() if r["event"] == "workflow_dispatch"]
    assert len(dispatched) == 2 and any("again: cancelled" in l for l in logs)
    dispatched[1].update(status="completed", conclusion="cancelled")
    _run(d, actions, start + timedelta(minutes=4), 30)
    assert len([r for r in actions.runs.values() if r["event"] == "workflow_dispatch"]) == 2   # once only
    # A success with no parlays run after it: the rebuild is dispatched.
    actions2 = FakeActions()
    d2 = dp.Dispatcher(actions2, target, PLAN, log=lambda *_: None)
    actions2.clock = start
    d2.step(start)
    next(r for r in actions2.runs.values()).update(status="completed", conclusion="success")
    _run(d2, actions2, start + timedelta(minutes=1), 20)
    assert [w for w, _ in actions2.dispatched] == ["nfl.yml", "parlays.yml"]
    # ...and none when one followed by itself.
    actions3 = FakeActions()
    d3 = dp.Dispatcher(actions3, target, PLAN, log=lambda *_: None)
    actions3.clock = start
    d3.step(start)
    next(r for r in actions3.runs.values()).update(status="completed", conclusion="success")
    actions3.add("parlays.yml", start + timedelta(minutes=3), event="workflow_run")
    _run(d3, actions3, start + timedelta(minutes=1), 20)
    assert [w for w, _ in actions3.dispatched] == ["nfl.yml"]


def test_a_change_in_the_soccer_price_file_starts_a_run_on_posting_afternoons():
    bodies = iter([b"a", b"a", b"b", b"b"])
    actions = FakeActions()
    d = dp.Dispatcher(actions, [], PLAN, log=lambda *_: None, fetch=lambda url: next(bodies))
    tue = datetime(2026, 12, 29, 14, 0, tzinfo=UTC)
    _run(d, actions, tue, 31)       # polls at :00 (baseline), :10, :20 (changed), :30
    # The competitions' prices are on (the owner's go-ahead) and PLAN's surplus covers them.
    assert actions.dispatched == [("soccer.yml", {"mode": "predict", "comp_odds": "true"})]
    wed = FakeActions()
    d = dp.Dispatcher(wed, [], PLAN, log=lambda *_: None, fetch=lambda url: (_ for _ in ()).throw(AssertionError))
    _run(d, wed, datetime(2026, 12, 30, 14, 0, tzinfo=UTC), 30)              # not a posting day: no poll
    assert wed.dispatched == []


def test_the_soccer_competitions_prices_are_switched_on_and_asked_once_a_day_within_the_surplus():
    """The European cups' and ESPN's other leagues' Odds API prices cost
    credits: on since the owner's go-ahead (2026-12-24), once a posting day,
    within the month's surplus; off, never asked."""
    assert dp.SOCCER_COMP_ODDS is True
    assert dp.soccer_inputs(PLAN, False, on=False) == {"mode": "predict"}
    rich = dict(PLAN, surplus=dp.SOCCER_COMP_ODDS_COST)
    assert dp.soccer_inputs(rich, False, on=True) == {"mode": "predict", "comp_odds": "true"}
    assert dp.soccer_inputs(rich, True, on=True) == {"mode": "predict"}
    assert dp.soccer_inputs(dict(PLAN, surplus=dp.SOCCER_COMP_ODDS_COST - 1), False, on=True) == {"mode": "predict"}
    assert dp.soccer_inputs(None, False, on=True) == {"mode": "predict"}
    wf = (ROOT / ".github" / "workflows" / "soccer.yml").read_text()
    assert "comp_odds:" in wf and "COMP_ODDS: ${{ inputs.comp_odds }}" in wf
    # the cost is one credit per competition with a key (h2h, one region)
    keys = re.findall(r'"(soccer_[a-z0-9_]+)"\)', (ROOT / "soccer" / "engine" / "soccer_comps.py").read_text())
    assert dp.SOCCER_COMP_ODDS_COST == len(set(keys)) > 0


def test_the_dispatcher_workflow_replaces_itself_and_may_dispatch():
    text = (ROOT / ".github" / "workflows" / "dispatcher.yml").read_text()
    assert "actions: write" in text and "cancel-in-progress: true" in text
    assert 'cron: "7 */3 * * *"' in text and "timeout-minutes: 350" in text and "--minutes 340" in text
    nfl = (ROOT / ".github" / "workflows" / "nfl.yml").read_text()
    assert "refresh_lines:" in nfl and "export ODDS_REFRESH=lines" in nfl
    assert "final_td:" in nfl and "export ODDS_REFRESH=final" in nfl


def test_fight_week_gets_a_daily_card_check_and_no_other_week_does():
    """F1-11: CHECK_HOUR each day while the card is within its fight week."""
    card = {"event": {"date": "2027-01-24", "name": "UFC 336"}}
    now = datetime(2027, 1, 20, 9, 0, tzinfo=timezone.utc)
    got = dp.ufc_check_targets(card, now)
    assert [t["at"].isoformat() for t in got] == ["2027-01-20T15:00:00+00:00", "2027-01-21T15:00:00+00:00"]
    assert dp.inputs_for(got[0], {"surplus": 100}) == {"mode": "check-card"}
    assert dp.ufc_check_targets(card, datetime(2027, 1, 10, 9, tzinfo=timezone.utc)) == []
    assert [t["at"].day for t in dp.ufc_check_targets(card, datetime(2027, 1, 25, 9, tzinfo=timezone.utc))] == [25]
    assert dp.ufc_check_targets({"event": {}}, now) == []


def test_the_pfl_card_runs_once_a_day_at_its_hour():
    now = datetime(2027, 1, 10, 9, tzinfo=timezone.utc)
    got = dp.pfl_targets(now)
    assert [t["at"] for t in got] == [datetime(2027, 1, 10, dp.PFL_HOUR, tzinfo=timezone.utc),
                                      datetime(2027, 1, 11, dp.PFL_HOUR, tzinfo=timezone.utc)]
    assert dp.inputs_for(got[0], None) == {"mode": "pfl"}
    late = dp.pfl_targets(datetime(2027, 1, 10, dp.PFL_HOUR + 2, tzinfo=timezone.utc))
    assert [t["at"].day for t in late] == [11]
