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

- [x] **2a. Opponent-adjusted stats** Built: 2826656 (A1). - strikes landed and absorbed, and takedowns,
      relative to what each opponent usually allowed or landed.
- [x] **2b. Recent damage** Built: 2826656 (A2). - KO / knockdown losses in the last 12-18 months, not just
      "ever knocked out".
- [x] **2c. Activity** Built: 2826656 (A3, UFC bouts only). - fights in the last 24 months.
- [x] **2d. Cardio in five-round fights** Built: 2826656 (A4, from ufc_rounds.csv.gz, through 2026-08-08). - late-round output held, crossed with a
      scheduled five-rounder.
- [x] **2e. Debutants' regional records** Built: 524360f (A5; both corners known on 88.8% of fights since 2015). - pre-UFC record from the Sherdog harvest
      (`engine/harvest_sherdog.py`, `engine/world_model.py`) for fighters with no UFC
      statistics.
- [x] **2f. Home country and travel** BLOCKED (524360f, A6): only 2 of 6,012 fights since 2015 have both homes, because fighter_profile.py reads the infobox key 'fightingoutof' instead of 'fighting_out_of'. Recorded as blocked in the test, per its plan. Unblocked 2026-12-20 (key fixed, profiles re-read a72bdcf) and tested on its own: fails rule (a). - fighting in the home country, and time zones
      crossed, if fighter country data exists point-in-time; otherwise recorded as
      blocked with the reason.
- [x] **2g. Pre-register the test** Registered: e693286 (sha256 48ebc2d3...); runner f801d98. Run once on 2026-12-20 (c45829d): A1-A4 and ALL fail rule (a). A5 could not run there (contract mismatch), so it got its own registered test (c36499c, sha256 d0005876...), run once: it fails rule (a) too. A6 blocked. Ship nothing; table in engine/README.md. (plan + sha256) before any result, run it once,
      ship passers through a PR, report to the user.

## NFL improvements (requested 2026-12-20, after the UFC work), in this order

- [x] **3a. Save anytime-TD prices every week.** Found already in place (since 2026-11-24 the price is logged beside each TD pick before kickoff). Added the missing half: nfl_export.td_vs_books and the Record card 'Touchdown picks against the books' (scored, we said, books said, flat-stake return est. with a game-resampled interval). Original note: Fetch the books' anytime-TD odds for the
      week's games when predict runs (the-odds-api, ODDS_API_KEY secret, costs credits),
      append them point-in-time (fetched_at) to an NFL data file, and commit them. Purpose:
      a record to judge, later, whether the TD picks would have made money. Show the book's
      no-vig chance beside ours only if marked as the book's.
- [x] **3b. Red-zone and goal-to-go usage in the TD model.** TESTED (d2ccf08, run once): both candidates pass, the coach set ships (-0.00035 log loss pooled 2020-26, -0.00050 in 2026). LIVE: nfl_coach.py, in nfl_td.FEATURES; tests/test_nfl_shipped_features.py requires the test's features on every row (predictions reproduced exactly, 2026 included). Original note: Re-test coach_td's red-zone
      candidate as a pre-registered test (plan + sha256 pushed before running; DEV 2014-19,
      CONFIRM 2020-25, run once). Ship into nfl_td.py only if it passes.
- [x] **3c. Who else is out.** TESTED (60b0320, run once): all three candidates pass (touchdowns -0.00036 log loss, rushing -0.11 yards MAE, receiving -0.05 yards; -0.0085, -1.5 and -0.5 where a big share is out). LIVE: nfl_vacated.py in nfl_td and nfl_props (rushing, receiving), read from each week's injury report in nfl_predict; reproduced exactly. OPEN DECISION: nfl_sgp2's pair (0.65, 0.45) was chosen on the old TD model; on the new one the same DEV rule picks (0.70, 0.40), a near tie (45.0% of 458 against 44.5% of 452 DEV tickets). Kept as chosen once; re-choosing is the owner's call. DECIDED 2026-12-22: the owner asked to test (0.725, 0.275) against it; registered e0a0ee7, run once e14af1f: on 2014-2025 SMALL hit 45.4% (435-523) against 44.5% (438-546), interval of the difference -1.6 to +3.4 points; the challenger ships (nfl_sgp2.PAIR_TEST). Original note: Keep nflverse injury reports from 2009 (not just 2025-26);
      build vacated targets and carries (teammates listed out); pre-registered test for the
      TD and yards models; ship only if it passes.
- [x] **3d. Wind and weather for totals.** TESTED (d060d67, run once): FAILS. DEV chose wind >= 18 mph; on 2016-25 the under won 40 of 73, lower bound 0.452 < 0.524. Lower thresholds did better on 2016-25 (reported only, not the rule); at most a hypothesis for a new test on stored forecasts. Nothing ships. Original note: Pre-registered test of a totals rule using the
      recorded game weather (an upper bound: live would need forecasts). The wind
      correlation with (total - closing total) was already seen, so state that the test is
      not blind to its direction. If it passes: store forecasts point-in-time going forward
      and confirm on them before anything ships.

## Backlog (from earlier sessions)

- [x] UFC A6 (home and travel): fix fighter_profile.py's infobox key ('fighting_out_of'),
      re-harvest the profiles, then test A6 in a pre-registered test of its own. Home base
      is today's value, not the value at each fight, so state that caveat in the test.
      Steps: (1) DONE parser fix + refresh_profiles.py + mode refresh-profiles (PR 58);
      (2) DONE refresh run on main (a72bdcf): 2,345 of 2,664 profiles hold a home base;
      (3) DONE re-measured: both homes known on 61.4% of fights since 2015, unblocked;
      (4) DONE registered candidate_home_test.py (sha256 f751fbe6...) before running;
      (5) DONE run once: model-only -0.0067 [-0.0151, +0.0011] fails rule (a); blend
      -0.0042 [-0.0066, -0.0020]. Nothing ships. The gain fades by year and reverses in
      2026, which points at the non-point-in-time home base.
- [ ] Optional, the user's call: a prospective A6 test on UFC fights after 2026-12-20
      (home bases read before those fights), registered separately; about a year of fights.

- [ ] Enter the next UFC card (2027-01-16) in `engine/predict_card.py` once it is announced.
- [ ] NFL and soccer apps: show the market's own record beside ours (redo of lost work,
      with the review fixes: 320px column overflow, soccer small-sample wording,
      market-vs-itself leagues, a LEVEL constant, a shorter home-lean label).
- [ ] UFC plan item 6: a bout without statistics is missing, not zero.
- [ ] NFL touchdown and soccer goals-level caveats.
- [ ] UFC: the 145 repaired Kaggle rows hold per-position accuracy in the share columns
      (engine/README.md, "Known fault"); recompute only with a test of its own.
