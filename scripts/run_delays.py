"""F1-16: how late each scheduled slot started, over the last week.

Read-only: lists each workflow's scheduled runs from GitHub's REST API (gh),
matches each to the cron slot it was for (the latest slot of the workflow's
own `cron:` lines) and prints the delay per slot. Nothing is committed.

GitHub's run list does not say which slot a run was for, and a busy day
can start several late slots back to back. So runs are matched to slots in
order: each run takes the earliest slot not yet taken, at or before it was
created and within MAX_BACK. A slot GitHub dropped shifts that matching (a
run then reads later than it was); the table says so.

    python scripts/run_delays.py [--days 7]
"""
import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
REPO = "Klukemma/YourMMA"
MAX_BACK = timedelta(hours=12)   # runs have started over 7 h late
DOW = {"SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6}


def _field(text, lo, hi, names=None):
    """The set of values a cron field allows."""
    out = set()
    for part in text.split(","):
        step = 1
        if "/" in part:
            part, step = part.split("/")
            step = int(step)
        for k, v in (names or {}).items():
            part = part.replace(k, str(v))
        if part == "*":
            a, b = lo, hi
        elif "-" in part:
            a, b = (int(x) for x in part.split("-"))
        else:
            a = b = int(part)
        out |= set(range(a, b + 1, step))
    return out


def parse_cron(line):
    m, h, dom, mon, dow = line.split()
    return (_field(m, 0, 59), _field(h, 0, 23), _field(dom, 1, 31), _field(mon, 1, 12),
            {d % 7 for d in _field(dow, 0, 7, DOW)}, dom != "*", dow != "*")


def matches(cron, t):
    m, h, dom, mon, dow, dom_set, dow_set = cron
    on_dow = (t.isoweekday() % 7) in dow
    # cron: with both day fields set, either may match.
    day = (t.day in dom or on_dow) if dom_set and dow_set else t.day in dom if dom_set else on_dow if dow_set else True
    return t.minute in m and t.hour in h and t.month in mon and day


def slots_between(crons, start, end):
    t, out = start.replace(second=0, microsecond=0), []
    while t <= end:
        if any(matches(c, t) for c in crons):
            out.append(t)
        t += timedelta(minutes=1)
    return out


def assign(slots, created_times):
    """Each run, in order, takes the earliest free slot at or before it was
    created and within MAX_BACK (None if there is none)."""
    free, out = list(slots), []
    for c in created_times:
        pick = next((s for s in free if c - MAX_BACK <= s <= c), None)
        if pick is not None:
            free = [s for s in free if s > pick]
        out.append(pick)
    return out


def crons_of(path):
    return [parse_cron(c) for c in re.findall(r'cron:\s*"([^"]+)"', Path(path).read_text())]


def _parse(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args(argv)
    since = (datetime.now(timezone.utc) - timedelta(days=args.days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{'workflow':28s} {'slot (UTC)':17s} {'created':17s} {'late':>8s}  conclusion")
    for wf in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        crons = crons_of(wf)
        if not crons:
            continue
        got = subprocess.run(["gh", "api", f"repos/{REPO}/actions/workflows/{wf.name}/runs?event=schedule"
                              f"&created=>={since}&per_page=100"], capture_output=True, text=True)
        if got.returncode:
            print(f"{wf.name:28s} could not list runs: {got.stderr.strip()[:80]}")
            continue
        lates = []
        runs = list(reversed(json.loads(got.stdout).get("workflow_runs", [])))
        made = [_parse(r["created_at"]) for r in runs]
        slots = slots_between(crons, made[0] - MAX_BACK, made[-1]) if made else []
        for r, created, slot in zip(runs, made, assign(slots, made)):
            late = None if slot is None else (created - slot).total_seconds() / 60
            if late is not None:
                lates.append(late)
            print(f"{wf.name:28s} {slot.strftime('%a %m-%d %H:%M') if slot else '?':17s} "
                  f"{created.strftime('%a %m-%d %H:%M'):17s} {'' if late is None else f'{late:.0f} min':>8s}  "
                  f"{r.get('conclusion') or r.get('status')}")
        if lates:
            print(f"{wf.name:28s} {len(lates)} runs: median {median(lates):.0f} min late, worst {max(lates):.0f} min")
    print("Runs are matched to slots in order; a slot GitHub dropped makes the runs after it read later.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
