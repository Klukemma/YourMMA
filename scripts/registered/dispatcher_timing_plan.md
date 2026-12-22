# F1-01: do game-day runs start on time? (pre-registered)

Registered before the dispatcher's first run and before any run it starts
is measured. Run once, after the measurement period ends; the result is
reported whatever it is.

## What is measured

**NFL kickoff windows.** The windows are the kickoffs of the 2026 NFL
weeks 17 and 18, the Wild Card round and the Divisional round (four game
weeks: kickoffs from 2026-12-25T00:00Z to 2027-01-19T12:00Z). They are
grouped as scripts/dispatcher.py groups them: kickoffs within 60 minutes
of each other are one window, starting at its first kickoff.

A window is **on time** when a run of "NFL predictions" in predict mode
(scheduled or dispatched), which ended with conclusion "success", started
(the run's `run_started_at`, from the Actions API) between 120 and 45
minutes before the window's first kickoff.

- **Pass:** at least 22 of every 24 windows are on time, i.e. a share of
  at least 22/24 (91.7%) of all windows in the period.

**Soccer posting afternoons.** These are the Tuesdays and Fridays in the
same period on which the dispatcher's log records a change to
football-data.co.uk's fixtures.csv. The change time is the first poll
that saw the new file.

An afternoon is **on time** when a "Soccer predictions" predict run
started within 30 minutes after that change time and ended with "success".

- **Pass:** at least 90% of those afternoons are on time.

## Baseline (reported beside the result, not a pass condition)

The same two measures, computed from the Actions API over 2026-10-01 to
2026-12-24, before the dispatcher.

- The NFL baseline uses that period's kickoff windows and the same 45-120
  minute rule.
- Soccer had no change log then, so its baseline is the share of
  Tuesday/Friday afternoons with any successful predict run between
  12:00 and 19:00 UTC, reported as context only.

## Rules

- Runs are read from the Actions API: workflow runs of nfl.yml and
  soccer.yml, with `created_at`, `run_started_at`, `event`, `conclusion`.
  A run's mode is taken from its log's first lines, and from the input
  for a dispatched run.
- A window with no successful run in the 45-120 minute band is a miss,
  whatever the cause (a GitHub outage included).
- Nothing in the rule is changed after this file is committed. A bug
  found in the dispatcher during the period is fixed. The fix's date is
  reported, and the result is reported both for the whole period and for
  the time after the fix.
