"""Start game-day runs on time (F1-01): a kickoff-timed dispatcher.

GitHub starts scheduled runs late under load - hours late on busy days -
but a run started by a dispatch starts at once. This script, run by
.github/workflows/dispatcher.yml every few hours, reads the day's targets
from files already in the repository, sleeps until each, dispatches the
normal run, watches it and dispatches it again once if it was cancelled.

    NFL     each kickoff window (kickoffs within an hour of each other):
            a predict run LEAD before its first kickoff, with fresh lines
            (refresh_lines: 3 credits) when the month's credit surplus covers
            them (nfl_odds.this_month), else without
    UFC     fight day: a predict run LEAD before the first prelim, with a
            fresh price (1 credit) when the surplus covers it - the
            fight-day price G1-12 asks for; and in fight week, a check-card
            run each day at CHECK_HOUR (F1-11, 0 credits); and every day a PFL
            card run at PFL_HOUR (P1-02, 0 credits)
    Soccer  Tuesday and Friday afternoons: football-data.co.uk's price file
            is read every POLL; when it changes, a predict run (free). With
            SOCCER_COMP_ODDS on (it is OFF: the owner's go-ahead to spend
            credits), the day's first such run also asks The Odds API for
            the European cups' and ESPN's other leagues' prices (comp_odds:
            1 credit per competition in play - h2h, one region), when the
            month's surplus covers SOCCER_COMP_ODDS_COST
    Parlays the same-day ticket rebuilds after every sport run
            (workflow_run); if none has followed a run this dispatcher
            watched within FOLLOW, it is dispatched

A target is skipped when a run of its workflow already started within
RECENT before it (a cron run, or another dispatcher's), and missed when the
dispatcher wakes more than GRACE after it - a run that late would be too
close to kickoff to matter. A newer dispatcher replaces an older one
(the workflow's concurrency group cancels it), so no lock file is needed;
the RECENT check keeps the newer one from dispatching what the older did.

Uses `gh api` (REST) with the workflow's token (actions: write). Prints
what it does, so the run's log is the record.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAD = timedelta(minutes=80)        # before the first kickoff or prelim
GRACE = timedelta(minutes=40)       # a target this far behind is missed, not run late
RECENT = timedelta(minutes=40)      # a run started this close before a target covers it
WINDOW = timedelta(minutes=60)      # kickoffs this close share one run
POLL = timedelta(minutes=10)        # the soccer price file, on posting afternoons
FOLLOW = timedelta(minutes=15)      # a sport run with no parlays run after it this long
SOCCER_DAYS, SOCCER_HOURS = (1, 4), range(12, 19)   # Tue, Fri; 12:00-18:59 UTC
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
NFL_LINE_COST, UFC_COST, TD_COST = 3, 1, 1
# The soccer competitions football-data.co.uk does not price
# (soccer/engine/soccer_comps.py: the ones with an Odds API key - UCL, UEL,
# UECL, the Copa Libertadores, the Saudi Pro League, the A-League, K League
# 1). SWITCHED OFF: it spends credits (at most 1 per key per run, 2 runs a
# week: about 14 a week, 61 a month) and needs the owner's go-ahead.
SOCCER_COMP_ODDS = False
SOCCER_COMP_ODDS_COST = 7
FINAL_TD_HOURS = 2                  # nfl_odds.FINAL_TD_HOURS: the games a final run prices
CHECK_HOUR = 15                     # UTC: the UFC fight-week card check (US morning)
PFL_HOUR = 13                       # UTC: the daily PFL card run (P1-02, 0 credits)
CHECK_DAYS_BEFORE, CHECK_DAYS_AFTER = 7, 1   # engine/check_card.py's fight week


def parse(iso):
    return datetime.strptime(iso.replace(".000", "")[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def stamp(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def gh(args, payload=None):
    cmd = ["gh", "api", *args] + (["--input", "-"] if payload is not None else [])
    try:
        out = subprocess.run(cmd, input=json.dumps(payload) if payload is not None else None,
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"gh api: {e}", file=sys.stderr)
        return None
    if out.returncode != 0:
        print(f"gh api {' '.join(args)}: {out.stderr.strip()[:300]}", file=sys.stderr)
        return None
    return json.loads(out.stdout) if out.stdout.strip() else {}


# ---------------------------------------------------------------- targets

def nfl_targets(week, now):
    """One target a kickoff window still ahead: LEAD before its first game."""
    kicks = sorted({parse(g["kickoff"]) for g in (week or {}).get("games", [])
                    if g.get("status") == "upcoming" and g.get("kickoff")})
    windows = []
    for k in kicks:
        if windows and k - windows[-1][-1] <= WINDOW:
            windows[-1].append(k)
        else:
            windows.append([k])
    per_kick = {}
    for g in (week or {}).get("games", []):
        if g.get("status") == "upcoming" and g.get("kickoff"):
            per_kick[parse(g["kickoff"])] = per_kick.get(parse(g["kickoff"]), 0) + 1
    return [{"workflow": "nfl.yml", "at": w[0] - LEAD, "kickoff": w[0], "games": len(w),
             "matches": sum(per_kick[k] for k in w if k - w[0] <= timedelta(hours=FINAL_TD_HOURS)),
             "label": f"NFL window {stamp(w[0])} ({len(w)} kickoff time{'s' if len(w) > 1 else ''})"}
            for w in windows if w[0] - LEAD + GRACE > now]


def ufc_targets(card, now):
    first = ((card or {}).get("event") or {}).get("first_start")
    if not first:
        return []
    t = parse(first)
    return [{"workflow": "update-dataset.yml", "at": t - LEAD, "kickoff": t, "label": f"UFC card {stamp(t)}"}] \
        if t - LEAD + GRACE > now else []


def ufc_check_targets(card, now):
    """F1-11: today's and tomorrow's CHECK_HOUR while the card on file is
    in fight week on that day (check_card.fight_week)."""
    try:
        day = datetime.strptime(((card or {}).get("event") or {})["date"], "%Y-%m-%d").date()
    except (KeyError, TypeError, ValueError):
        return []
    out = []
    for k in (0, 1):
        at = datetime(now.year, now.month, now.day, CHECK_HOUR, tzinfo=timezone.utc) + timedelta(days=k)
        if at + GRACE > now and at.date() - timedelta(days=CHECK_DAYS_AFTER) <= day <= at.date() + timedelta(days=CHECK_DAYS_BEFORE):
            out.append({"workflow": "update-dataset.yml", "at": at, "kind": "check-card",
                        "label": f"UFC card check {stamp(at)}"})
    return out


def pfl_targets(now):
    """P1-02: today's and tomorrow's PFL_HOUR - the PFL card is read from
    Wikipedia and predicted once a day, whatever is on file."""
    out = []
    for k in (0, 1):
        at = datetime(now.year, now.month, now.day, PFL_HOUR, tzinfo=timezone.utc) + timedelta(days=k)
        if at + GRACE > now:
            out.append({"workflow": "update-dataset.yml", "at": at, "kind": "pfl", "label": f"PFL card {stamp(at)}"})
    return out


def soccer_inputs(plan, asked_today, on=None):
    """The posting-afternoon soccer run's inputs: free, unless the
    competitions' prices are switched on, not yet asked today, and the
    month's surplus covers them."""
    on = SOCCER_COMP_ODDS if on is None else on
    if on and not asked_today and plan is not None and plan["surplus"] >= SOCCER_COMP_ODDS_COST:
        return {"mode": "predict", "comp_odds": "true"}
    return {"mode": "predict"}


def inputs_for(target, plan):
    """The dispatch's inputs: a paid refresh only while the month's surplus
    covers it (F1-03); the run itself still predicts without one."""
    if target["workflow"] == "nfl.yml":
        paid = plan is not None and plan["surplus"] >= NFL_LINE_COST
        # F1-02: the window's TD prices too (1 credit a game within
        # FINAL_TD_HOURS of the run's first kickoff), only while the
        # surplus covers the lines and them.
        td = paid and plan["surplus"] >= NFL_LINE_COST + TD_COST * target.get("matches", 0)
        return {"mode": "predict", "refresh_lines": "true" if paid else "false",
                "final_td": "true" if td else "false"}
    if target.get("kind") == "check-card":
        return {"mode": "check-card"}
    if target.get("kind") == "pfl":
        return {"mode": "pfl"}
    if target["workflow"] == "update-dataset.yml":
        paid = plan is not None and plan["surplus"] >= UFC_COST
        return {"mode": "predict", "refresh_odds": "true" if paid else "false"}
    return {"mode": "predict"}


# ---------------------------------------------------------------- the API

class Actions:
    def __init__(self, repo, ref="main", api=gh):
        self.repo, self.ref, self.api = repo, ref, api

    def runs_since(self, workflow, since):
        q = urllib.parse.quote(f">={stamp(since)}", safe="")
        r = self.api([f"repos/{self.repo}/actions/workflows/{workflow}/runs?created={q}&per_page=50"])
        return (r or {}).get("workflow_runs", [])

    def dispatch(self, workflow, inputs):
        return self.api([f"repos/{self.repo}/actions/workflows/{workflow}/dispatches", "-X", "POST"],
                        {"ref": self.ref, "inputs": inputs}) is not None

    def run(self, run_id):
        return self.api([f"repos/{self.repo}/actions/runs/{run_id}"])


# ---------------------------------------------------------------- the loop

class Dispatcher:
    def __init__(self, actions, targets, plan=None, log=print, fetch=None):
        self.actions, self.plan, self.log = actions, plan, log
        self.pending = sorted(targets, key=lambda t: t["at"])
        self.watching = []          # {"workflow", "inputs", "since", "id", "retried", "label"}
        self.fetch = fetch
        self.soccer_seen = None
        self.soccer_polled = None
        self.soccer_odds_day = None     # the UTC day the competitions' prices were last asked for

    def step(self, now):
        """Do whatever is due at `now`. Returns nothing; logs each act."""
        for t in [t for t in self.pending if t["at"] <= now]:
            self.pending.remove(t)
            if now - t["at"] > GRACE:
                self.log(f"missed {t['label']}: woke {int((now - t['at']).total_seconds() // 60)} min after its time")
                continue
            covering = [r for r in self.actions.runs_since(t["workflow"], t["at"] - RECENT)
                        if r.get("conclusion") != "cancelled"]
            if covering:
                self.log(f"skip {t['label']}: run {covering[0].get('id')} started {covering[0].get('created_at')}")
                continue
            self._start(t["workflow"], inputs_for(t, self.plan), now, t["label"])
        self._soccer(now)
        self._watch(now)

    def _start(self, workflow, inputs, now, label, retried=False):
        if self.actions.dispatch(workflow, inputs):
            self.log(f"dispatched {label}: {workflow} {json.dumps(inputs, sort_keys=True)}")
            self.watching.append({"workflow": workflow, "inputs": inputs, "since": now - timedelta(seconds=5),
                                  "id": None, "retried": retried, "label": label, "done_at": None})
        else:
            self.log(f"could not dispatch {label}")

    def _watch(self, now):
        for w in list(self.watching):
            if w["id"] is None:
                runs = [r for r in self.actions.runs_since(w["workflow"], w["since"])
                        if r.get("event") == "workflow_dispatch"]
                if not runs:
                    continue
                w["id"] = min(runs, key=lambda r: r.get("created_at", ""))["id"]
            if w["done_at"] is None:
                r = self.actions.run(w["id"]) or {}
                if r.get("status") != "completed":
                    continue
                w["done_at"] = now
                self.log(f"{w['label']}: run {w['id']} {r.get('conclusion')}")
                if r.get("conclusion") == "cancelled" and not w["retried"]:
                    self.watching.remove(w)
                    self._start(w["workflow"], w["inputs"], now, w["label"] + " (again: cancelled)", retried=True)
                    continue
                if r.get("conclusion") != "success" or w["workflow"] == "parlays.yml":
                    self.watching.remove(w)
                continue
            # A sport run that succeeded: the parlays rebuild should follow it.
            if now - w["done_at"] >= FOLLOW:
                self.watching.remove(w)
                if not self.actions.runs_since("parlays.yml", w["done_at"] - timedelta(minutes=2)):
                    self._start("parlays.yml", {}, now, f"parlays after {w['label']}")

    def _soccer(self, now):
        if self.fetch is None or now.weekday() not in SOCCER_DAYS or now.hour not in SOCCER_HOURS:
            return
        if self.soccer_polled is not None and now - self.soccer_polled < POLL:
            return
        self.soccer_polled = now
        body = self.fetch(FIXTURES_URL)
        if body is None:
            return
        digest = hashlib.sha256(body).hexdigest()
        if self.soccer_seen is None:
            self.soccer_seen = digest       # the file as this dispatcher first found it
            return
        if digest != self.soccer_seen:
            self.soccer_seen = digest
            inputs = soccer_inputs(self.plan, self.soccer_odds_day == now.date())
            if inputs.get("comp_odds") == "true":
                self.soccer_odds_day = now.date()
            self._start("soccer.yml", inputs, now, f"soccer prices posted (seen {stamp(now)})")


def fetch_url(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "yourmma-dispatcher"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    except Exception as e:      # a failed poll is retried at the next one
        print(f"poll {url}: {e}", file=sys.stderr)
        return None


def credit_plan(now):
    """nfl_odds.this_month, or None when it cannot be read (then nothing
    paid is asked for)."""
    try:
        sys.path.insert(0, str(ROOT / "nfl" / "engine"))
        import nfl_data as nd
        import nfl_odds as no
        return no.this_month(nd.load_games(), now)
    except Exception as e:
        print(f"credit plan: {e}", file=sys.stderr)
        return None


def load_json(path):
    try:
        return json.loads((ROOT / path).read_text())
    except (OSError, ValueError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=340, help="how long to keep watching")
    ap.add_argument("--repo", default=None)
    a = ap.parse_args(argv)
    import os
    repo = a.repo or os.environ["GITHUB_REPOSITORY"]
    start = datetime.now(timezone.utc)
    end = start + timedelta(minutes=a.minutes)
    targets = [t for t in nfl_targets(load_json("nfl/app/data/week.json"), start)
               + ufc_targets(load_json("app/data/card.json"), start)
               + ufc_check_targets(load_json("app/data/card.json"), start)
               + pfl_targets(start) if t["at"] < end]
    plan = credit_plan(start)
    print(f"dispatcher {stamp(start)} until {stamp(end)}; credits: "
          + (f"{plan['left']:g} left, surplus {plan['surplus']:.0f}" if plan else "plan unreadable - nothing paid"))
    for t in targets:
        print(f"  target {stamp(t['at'])}: {t['label']}")
    d = Dispatcher(Actions(repo), targets, plan, fetch=fetch_url)
    while True:
        now = datetime.now(timezone.utc)
        d.step(now)
        if now >= end or (not d.pending and not d.watching and not _soccer_ahead(now, end)):
            break
        time.sleep(60)
    print(f"dispatcher done {stamp(datetime.now(timezone.utc))}")
    return 0


def _soccer_ahead(now, end):
    """Whether a soccer posting afternoon falls before `end`."""
    t = now
    while t < end:
        if t.weekday() in SOCCER_DAYS and t.hour in SOCCER_HOURS:
            return True
        t += timedelta(minutes=30)
    return False


if __name__ == "__main__":
    sys.exit(main())
