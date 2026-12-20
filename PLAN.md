# Work plan

Live checklist for the work in progress. Update it as each step lands: tick the box, add
the commit or PR, and note anything left over. If a session runs out of tokens, the next
one starts from the first unticked box.

Rules that apply to every item (see engine/README.md and nfl/README.md):

- Point in time only: a number shown for a game or fight uses only what was known before it.
- A missing number is shown with its reason, never as 0 and never guessed.
- No number or result-dependent word is hand-typed into app text; it is read from data.
- A model change ships only after a test written down (plan + sha256) before its results
  were computed, and only if it passes that test. A test that fails is recorded, not hidden.
- Agents commit on `claude/mma-engine-mobile-access-9n46vz` and push after every commit.

## Tonight (requested 2026-12-20), in this order

### 1. NFL

- [x] **1a. Refresh this week's NFL predictions** (nfl.yml `predict`, fresh prices). Done: f0af65c.
- [x] **1b. Touchdown picks: each player's last 5 games.** Done: 7551a10. Beside every player in the
      touchdown list: his last five games before this one, each with its date, opponent,
      carries, targets, rushing + receiving yards and touchdowns scored. Fewer than five
      shows what exists and says so. Shown in the app (folded) and in `yournfl.html`.
- [x] **1c. Each team's last 5 games, per upcoming matchup.** Done: b73ef7a. A small table per team:
      date, opponent, won or lost, the score (points for and against), and whether our
      system had them as the favourite before kickoff, read from the logged predictions
      (`nfl/data/prediction_history.json`). A game our system did not log says "not
      logged" rather than borrowing a number from somewhere else.
- [x] **1d. List the NFL system's variables** Done: nfl/VARIABLES.md (measured 2026-12-20). the way the UFC list was given: what each
      group is, how many, and how strong each is on its own (measured, not typed).

### 2. UFC: six candidate variables (only after section 1)

Each is built point-in-time, then tested together in ONE pre-registered walk-forward test
against the current 126 winner-model variables (and against the market blend). Only the
ones that pass ship; the rest are recorded with their numbers in engine/README.md.

- [ ] **2a. Opponent-adjusted stats** - strikes landed and absorbed, and takedowns,
      relative to what each opponent usually allowed or landed.
- [ ] **2b. Recent damage** - KO / knockdown losses in the last 12-18 months, not just
      "ever knocked out".
- [ ] **2c. Activity** - fights in the last 24 months.
- [ ] **2d. Cardio in five-round fights** - late-round output held, crossed with a
      scheduled five-rounder.
- [ ] **2e. Debutants' regional records** - pre-UFC record from the Sherdog harvest
      (`engine/harvest_sherdog.py`, `engine/world_model.py`) for fighters with no UFC
      statistics.
- [ ] **2f. Home country and travel** - fighting in the home country, and time zones
      crossed, if fighter country data exists point-in-time; otherwise recorded as
      blocked with the reason.
- [ ] **2g. Pre-register the test** (plan + sha256) before any result, run it once,
      ship passers through a PR, report to the user.

## Backlog (from earlier sessions)

- [ ] Enter the next UFC card (2027-01-16) in `engine/predict_card.py` once it is announced.
- [ ] NFL and soccer apps: show the market's own record beside ours (redo of lost work,
      with the review fixes: 320px column overflow, soccer small-sample wording,
      market-vs-itself leagues, a LEVEL constant, a shorter home-lean label).
- [ ] UFC plan item 6: a bout without statistics is missing, not zero.
- [ ] NFL touchdown and soccer goals-level caveats.
- [ ] UFC: the 145 repaired Kaggle rows hold per-position accuracy in the share columns
      (engine/README.md, "Known fault"); recompute only with a test of its own.
