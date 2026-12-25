# YourNFL

NFL game predictions, built the way the MMA engine next door is built: point-in-time
features, a model measured walk-forward against the closing market, picks logged before
kickoff and graded afterwards, and a phone app that shows the numbers with their measured
record beside them.

The phone app is at **https://klukemma.github.io/YourMMA/nfl/app/**. Open it on a phone and
use Add to Home Screen. `nfl/app/yournfl.html` is a single offline copy of the same app.

## One installed app for all four (I1-02), and decimal odds (I1-04)

The four pages - MMA (`app/`), NFL (`nfl/app/`), Soccer (`soccer/app/`) and Multi
(`parlays/app/`) - install as **one** app. All four link the same manifest,
`app/manifest.json`, whose `scope` is `../` (the whole site: `/YourMMA/` on Pages, `/` on
the local test server), so an install from any of the four pages is the same app, and the
switch at the top (MMA · NFL · Soccer · Multi) stays inside its window instead of opening a
browser tab. Its `start_url` is `app/?open=last`: the MMA page goes straight on to the app
used last (each page notes itself in `localStorage` as it opens), after registering its own
worker so the start page also opens with no signal. Long-press the icon for NFL, Soccer and
Multi shortcuts. Each app keeps its own service worker and cache, so each still works
offline on its own.

Installs made before this change: the manifest kept MMA's `id` (`yourmma-fight-desk`) and its
address, so an existing MMA install updates in place and becomes the one window. An existing
NFL, Soccer or Multi install keeps its own `id`, which no page links any more: the browser
leaves it as it was (it still opens and works offline, but the switch still leaves its
window). Install once from any page to get the one window; the old icon can then be removed.
The old per-app `manifest.json` files stay, unlinked, as the record of what those installs
hold. On an iPhone, Add to Home Screen adds the page you are on, with its own icon and name.

**Decimal odds.** The menu (⋯ beside the switch) has an Odds choice - American, or with
decimal - kept on the phone for all four apps (off by default, and off when storage is
blocked). With it on, every American price reads like `+150 (2.50)`; estimated prices keep
their est. mark. One formatter, `DESK.odds` in `shared/desk.js`, prints every price, and the
tab on screen redraws when the choice changes.

## How a pick is made

| Layer | What it is | Measured, 2016-2025 (walk-forward) |
|---|---|---|
| Elo | 538-style team ratings with a margin-of-victory multiplier and offseason regression | 64.0% of winners |
| Model | L1-regularised logistic regression on Elo, offensive/defensive EPA per play, the starting QB's EPA per dropback, rest, byes, short weeks, time zones, division and neutral-site flags | 64.4%, log loss 0.6245 |
| Pick | the model blended with the market's no-vig moneyline and its spread; the blend is fitted on earlier seasons' (from 2003) out-of-sample predictions | 66.4%, log loss 0.6080 (closing favourite: 66.6%, 0.6085) |

The confidence bands (STRONG 75%+, SOLID 65%+, LEAN 55%+, TOSS-UP) are probability bands,
and each one's hit rate is measured on 2016-2025 and printed in the app. No game is ever
labelled a bet. Backing the model wherever it disagreed with the closing moneyline made a
little in 2006-2015 and lost 7-10% in 2016-2025, so that label is switched off by
`nfl_backtest.value_gate`. It turns itself on only if a re-measured edge is profitable in
both periods.

**Late season (weeks 17-18).** Teams that have clinched, or are out, may rest starters,
and resting is not on the injury report: neither the pick nor the scorer lists can see it.
In regular-season weeks 17 and 18 only, the Week, TD and Parlays tabs say so once, above
the list, with when the prices were fetched (`nfl_export.REST`).

## Players

Every game card also carries:

- **Each team's last five games, with our call.** A small table per team: the date, the opponent
  (@ away), won or lost, the score (points for and against) and our system's call before that
  game's kickoff - favourite or underdog at the win chance logged in
  `nfl/data/prediction_history.json` (`home_prob`, or one minus it for the away side), read by the
  schedule's own game id (`nfl_form.our_call`). A game with no logged chance (logging began in 2026
  week 6) says "not logged", and one whose last log line is not strictly before kickoff says
  "logged after kickoff"; neither is filled from anywhere else. The record and the dots beside
  each team's name are unchanged.
- **Most valuable players**, for each team. Offence is ranked by expected points added (EPA)
  this season, the points a player's plays added above an average play in the same situation.
  Before week 5, last season's per-game rate fills in. Defenders are ranked by the plays they
  make themselves: sacks, takeaways, passes defended and tackles for loss.
- **Absence alerts.** A listed player who is out or doubtful, or a most valuable player who is
  questionable, leads the card. This is read from the official injury report, the weekly roster
  (injured reserve and game-day inactives) and, once a game is over, its snap counts.
- **Most likely to score a touchdown.** For each team's top three, this is the chance of a
  rushing or receiving TD if the player plays (`nfl_td.py`). It is built from his recent carries,
  targets, snaps and scoring, and his team's expected points from the betting line. Measured
  walk-forward on 2013+ snap-count games against a position base rate (log loss 0.444) and
  usage alone (0.403), it scores 0.395 in 2020-2025. Each team's most likely scorer scored
  43.5% of the time against the 41.1% the model gave, and at least one of the top three scored
  74% of the time. These picks are logged before kickoff and graded from the box score.

  Below the top three, folded, is everyone else a bettor can back to score: every QB, RB, FB, WR
  and TE on the team's latest roster who is active on it - or was a game-day inactive in an
  earlier week, which says nothing about this one (a team on a bye, or a run made before the
  new week's roster is out, would otherwise drop a starter coming back) - less players ruled
  out, off the active roster, or on another team's roster since (`nfl_predict._roster_now`,
  `nfl_td.predict_roster`; the top three draw from the same roster). A chance is printed only for a group the walk-forward measured as
  well calibrated - mean chance within 20% of the scoring rate and log loss under the position
  base rate, in both 2014-2019 and 2020-2025 (`report()["by_usage"]`, re-measured every run).
  The top three's candidates (weighted carries + targets of 1 or more) pass: 1-3 said 9.5% and
  9.7% where 9.0% and 8.4% scored, 3+ said 24.6% and 25.0% where 25.2% and 26.0% did. The
  others do not, so they are listed with a dash: under 0.5 said 4.2% and 3.7% where 3.1% and
  2.7% scored, 0.5-1 said 6.2% where 4.9% scored in 2014-2019, and players with no NFL game said
  3% where 8% scored. A team's last starting quarterback is a candidate at any usage, as
  before; under 1 his chance follows his group like everyone else's (no player under 1 ranked
  in a team's top three in the walk-forward, 6,806 team-games of 2014-2026, so the top three
  are unchanged). The top three are players with a chance only. The whole list is logged
  before kickoff (`home_td_all`, `away_td_all`) and graded as the top three are
  (`grade_touchdown_lists`).
- **Each scorer's last five games.** Under every player in the touchdown lists, folded: his last
  five games before this one's kickoff, newest first - the date, the opponent (home or away, and
  the team he played for if it was another), carries, targets and receptions, rushing + receiving
  yards and touchdowns, and whether he scored (`nfl_form.PlayerHistory`). A game counts if he
  took an offensive snap or has a box-score line, for any team, regular season or playoffs,
  reaching back into last season. Fewer than five are listed as they are, with the reason ("3 NFL
  games on file"); none is padded. A team's recent game whose box score is not on file yet is left
  out of every list, and the list says so. Shown, never logged.
- **Touchdown meters.** Beside every listed player, on each team (Teams, and Record's table) and
  overall (Record), two meters from the live record, as "X of Y" and a percentage:
  - **Top 3 → scored**: of the times he was in his team's logged top three and played, how often
    he scored a rushing or receiving touchdown (a pick who did not play is left out);
  - **Not top 3 → no TD**: of the times he played outside it, how often he did not score.

  For games logged with the whole list, "not top 3" is the rest of that list who played. Games
  whose pick was logged before the list was (the top three only: games of 2026 weeks 6 to 8;
  a week-8 game still to kick off when the list arrived was re-logged with it) rebuild it from
  the snap counts: every other player of the team who took an offensive snap at QB, RB, FB, WR
  or TE, his touchdowns from the box score (none without a box-score line); the app marks each
  week that has such games, and says "in some games" when a week mixes the two. A team's sheet
  counts each player's games for that team only, so its players add up to the team's meters
  (a player who moved teams carries `by_team`).
  They are computed at every run from the log and the box scores (`nfl_export.td_meters`), so
  a game whose snap counts land late counts as soon as they do. A meter with no games is a
  dash, never 0%.
- **Projected yards.** Passing, rushing and receiving yards for each key player, plus each
  team's projected leaders (`nfl_props.py`). Each projection is the middle of what his recent
  usage and his team's expected points point to. Measured 2020-2025:
  - passing: 56 yards off on average, against 67 for the QB's own recent average;
  - rushing: 18 off, against 19;
  - receiving: 18 off, against 20.

  Players went over about half the time, as a middle number should. Each team's leaders are
  logged before kickoff and graded. Rushing also reads the player's own line on the injury
  report - Questionable, Doubtful or Out, and whether he missed or was limited in his last
  practice (`nfl_injury_tag.py`, shipped by a pre-registered test, B1-08).
  It also hands back the share a returning teammate's stand-ins took while he was out
  (`nfl_returning.py`, shipped by a pre-registered test, B1-06).
  Rushing and receiving also read the player's last game on its own - his snap share, whether
  he left early or lost his role, and how far his shares moved (`nfl_last_game.py`, shipped by
  a pre-registered test, B1-09); the touchdown chance reads the same, and for a player new to
  the league where he was drafted (`nfl_draft_prior.py`, B1-16).
  The receiving number is then moved to the middle outcome of projections like it, so a
  team's top receivers go over about half the time (`nfl_median_map.py`, shipped by a
  pre-registered test, B1-11; the performance report measures it as `median_map`).
- **Player news.** Headlines from public NFL news feeds (`nfl_news.py`, fetched by the runner)
  that name either team or one of their rostered players, published before kickoff.

All of these are shown, not applied. The pick moves only for the starting quarterback.

## What was tried and not shipped

Each family was explored in parallel against the same walk-forward harness. The rule:
choose on 2006-2015, and ship only what does not make 2016-2025 worse for the pick.

- **Shipped, from the learner family:** an L1 winner model, the spread as a third blend
  input, and blend history from 2003. The pick's 2016-2025 log loss went from 0.6087 to
  0.6080, under the market's 0.6085.
- **Model alone better, pick not, so not shipped:**
  - a starting-QB adjustment to Elo with a moving home-field edge;
  - a "QB form gap" feature (the starter against the quarterbacks behind the team's recent
    EPA).

  Both improve the model in both periods. They do not improve the pick in 2016-2025,
  because the closing line already prices quarterback changes.
- **No gain:**
  - EPA variants: decay, pass/rush splits, opponent adjustment, turnover luck;
  - Elo tuning;
  - recency weighting, rolling windows, gradient boosting, calibration;
  - roughly 200 spread and total configurations. None beats -110 in both periods.
- **Line movement (A1-02), stopped at the probe** (`nfl/engine/probe_lines.py`, run once on
  2026-12-22; `nfl/data/lines_probe/report.json`). The test of open-to-close movement needs an
  opening and a closing price for at least 90% of past games, close to nflverse's. aussportsbetting.com
  answered with a bot check, which is not worked around. ESPN's odds feed has both prices only for
  2024-2025. Of 6 games sampled per season from 2006 to 2025, 2006-2011 carry no price, 2012-2021 a
  current line only and 2022-2023 a close without an open. The stop rule fails, so the test was not
  registered.
- **Wind and passing yards (F1-12), failed** (`nfl/engine/experiments/wind_pass_yards_test.py`,
  registered and run once on 2026-12-22). The game's recorded wind was added to the passing-yards
  ridge, as an upper bound on what any forecast could know. On 2016-2025 it moved the error by
  -0.18 yards a QB-game, and the 95% interval reached 0 (-0.36 to +0.0007). So no forecast store
  was started and the weather question for passing yards is closed. The effect is below what the
  test could detect (0.25 yards), so this is not proof that wind does nothing. The gain was in
  winds of 15 mph and up, which is only a hypothesis for a new test.
- **Game-day weather: the total, receiving and rushing yards, failed; shipped for the total by the
  owner's choice** (`nfl/engine/experiments/weather_test.py`, registered and run once on
  2026-12-25). `nfl/engine/nfl_weather.py` stores each open-air game's wind, rain and temperature
  over its first three hours from Open-Meteo (free, no key): the reanalysis since 2002 (what a
  model is fitted on) and the forecast issued the day before (from 2024, what a test is judged on).
  Wind, strong wind, rain and cold were added to the game total and to receiving and rushing yards,
  judged at a family-wise 95% on 2024-2026. None cleared it. The total's error moved -0.09 points a
  game (-0.21 to +0.03; the smallest effect the test could see was 0.15), most in rough weather:
  -1.15 in wind of 15 mph and up (26 games), -0.39 in rain, -0.41 in freezing cold. With the actual
  weather on 2016-2023 it cleared (-0.10, -0.18 to -0.02). Receiving yards -0.009, rushing nothing.
  After the result the owner chose to have the total read the weather anyway: the model's total,
  its predicted score and the bet board's side of the total use the latest forecast, and each card
  says the test did not pass. The side of the closing total it took on 2024-2026 won 52.0% of 791
  (without weather: 51.7%); that record, read with the day-ahead forecast, is printed under the
  total pick. The first-touchdown side keeps the total without weather.
- **Game-day weather in the touchdown chances, failed; shipped by the owner's instruction**
  (`nfl/engine/experiments/weather_td_test2.py`, registered and run once on 2026-12-25). The owner
  asked that bad weather lower the touchdown chances. The same weather, plus wind and rain again for
  wide receivers and tight ends, was added to the touchdown model and judged by log loss on
  2024-2026 at 95%: -0.00003 a player-game (-0.00026 to +0.00020; the smallest effect the test could
  see was 0.0004). In rough weather the chances fall (receivers' by about a point); 2024 alone was
  worse with it. The plan shipped it whatever the verdict unless it was measured to hurt, so the
  chances read the latest forecast, and each card says the test did not pass. Its first
  registration (`weather_td_test.py`) scored nothing: its baseline missed the shipped model's by
  2e-5, so it stopped before computing a log loss, and it was re-registered with the shipped code's
  own fit.

- **The player's own injury tag (B1-08 with C1-08)** (`nfl/engine/experiments/own_injury_test.py`,
  registered and run once on 2026-12-23; family of four, the vacated design). The player's own
  Questionable or Doubtful tag and his final practice status passed for rushing yards only
  (-0.009 yards, every period better) and shipped there. They failed for touchdowns (-0.00003 log
  loss, 2014-2019 worse) and receiving yards (2026 worse), and Questionable teammates counted at
  their chance of sitting made touchdown chances slightly worse. The touchdown arm met C1-08's own
  2020-2025 rule (the Questionable rows' mean chance moved from 21.4% to 19.5% against 18.3%
  scored) but not the family's, so nothing changed there. The ticket's touchdown leg now shows the player's status on the
  game's injury report (Out, Doubtful or Questionable) beside "chance if he plays": a fact, so
  no test; the chance is unchanged.
- **The game script's run/pass mix (B1-13)** (`nfl/engine/experiments/script_volume_test.py`,
  registered and run once on 2026-12-23; family of three). The team's expected designed runs and
  dropbacks from the spread, total, home field and its own pass habit, times the player's share.
  None passed: rushing +0.002 yards, receiving -0.0007, passing -0.03 with a wide interval.
  Implied points and the player's own volume already carry it; nothing shipped.
- **A change of starting quarterback (B1-15)** (`nfl/engine/experiments/qb_change_test.py`,
  registered and run once on 2026-12-23; family of three). Who gets the ball when the starter
  changes: the change by position, the new starter's rating against the passers the player had,
  and how much the new starter runs. None passed: touchdowns worse (+0.00016), rushing mixed,
  receiving -0.009 yards with its interval just reaching 0. Nothing shipped.
- **The opponent's defenders out (A1-13)** (`nfl/engine/experiments/opp_defense_test.py`,
  registered and run once on 2026-12-23; family of three). How much of the opposing defence's
  usual playing time is listed Out or Doubtful, backs and front seven apart. All three arms were
  worse: touchdown log loss +0.00007, rushing +0.003 yards, receiving +0.004 yards. The implied
  points already carry it; nothing shipped.
- **Defences that funnel targets to tight ends or backs (B1-14), dropped at its gate**
  (`nfl/engine/experiments/funnel_gate.py`, `funnel_gate.json`). Reading targets only, a
  defence's share of targets to tight ends in the first half of a season correlated 0.13 with the
  second half (backs 0.21) over 2014-2019, under the 0.3 gate. Not sticky enough to model; nothing
  built.
- **Injured reserve as "who else is out" (B1-07), stopped at its timing audit**
  (`nfl/engine/experiments/reserve_audit.py`, `reserve_audit.json`). Before any feature work, the
  weekly roster status was checked for dates after the game: 7.9% of reserve rows belong to
  players who took a snap that week, over the 1% gate, so it stopped. The bad rows are 2013-2015's
  (reserve status with an active code); from 2017 on none snapped. Re-opening it on the reserve
  codes, or from 2016 on, is the owner's call.
- **A 50% range beside each yards number (B1-12)** (`nfl/engine/experiments/band_test.py`,
  registered and run once on 2026-12-23). The range half of past games like his fell in, to be
  shown only where it was measured to hold half the games in every group of 300 or more. None of
  receiving, rushing or passing passed (overall 48-52%, but quarterbacks' small rushing numbers
  held 39-41% and receivers projected 5-10 yards 57%), so no range is shown. The plan warned the
  rule fails a perfect range by chance 74-97% of the time; some of these misses are larger than
  that noise.
- **Where a player was drafted (B1-16)** (`nfl/engine/experiments/draft_prior_test.py`, registered
  and run once on 2026-12-23; one test). The draft pick and years since the draft, in full at a
  player's first game and fading as he plays. It passed and shipped into the touchdown chance:
  log loss -0.0010 over every row, better in 2014-2019, 2020-2025 and 2026, and -0.032 on
  players' first games. Players with no NFL game still show no chance: their group now measures
  within the shipping rule, but the bet stands whenever he is active, so his chance of getting an
  offensive snap has to be measured first.
- **Air yards and target depth (B1-20)** (`nfl/engine/experiments/air_yards_test.py`, registered
  and run once on 2026-12-23; family of two). A receiver's share of his team's air yards, how far
  downfield he is thrown to and what he gains after the catch; the team's and the passer's depth
  for passing. Neither passed: receiving +0.001 yards (the test could see 0.007), passing +0.03.
  Nothing shipped.
- **True medians for the yards numbers (B1-11)** (`nfl/engine/experiments/median_map_test.py`,
  registered and run once on 2026-12-23). A map fitted on earlier seasons moves each projection to
  the middle outcome of projections like it, keeping the order of players. Receiving passed and
  shipped: each team's top three receivers went over 50.3% of the time (51.8-51.9% before) and the
  average miss fell 0.06 yards. Rushing failed (its 80+ group moved half a point further from
  50%), and passing failed (no closer to 50%). A check on the games through 2027 can still take
  the receiving map back.
- **Last-game snap signals (B1-09)** (`nfl/engine/experiments/last_game_test.py`, registered and
  run once on 2026-12-23; family of three). The player's last game read on its own: his snap share,
  whether it was under half his usual share (an injury exit or a benching), and how far his
  carry and target shares moved. All three passed and shipped: touchdown log loss -0.00027,
  rushing -0.071 yards, receiving -0.045 yards, better in 2014-2019, 2020-2025 and 2026 each.
- **Returning teammates (B1-06)** (`nfl/engine/experiments/returning_test.py`, registered and run
  once on 2026-12-23; family of three). When a starter comes back, the share his teammates took
  while he was out is handed back. It passed for rushing yards (-0.025 yards, every period
  better; -1.2 yards where a large share returned) and shipped there. It failed for touchdowns
  (2014-2019 worse) and receiving yards (pooled interval reached 0). A teammate counts as back only
  with a sign before kickoff: on the game's injury report but not Out or Doubtful, or off it after
  an Out week.
- **Goal-line expected TDs (B1-04), stopped at its first gate**
  (`nfl/engine/experiments/goal_line_gate.py`, 2014-2019 only). The approver's kill switch: on
  2014-2019 the player's own red-zone and goal-to-go shares, added on top of the coach set, made the
  touchdown log loss worse (+0.00005, SE 0.00008), so the yard-bucket version was not built.
- **Weather forecasts for passing yards (A1-16)** are the same work as F1-12 above and close with
  it: no forecast store was started. (2026-12-25: a store exists now, for the total and the
  touchdown chances above; passing yards still do not read it.)

## The game card at a glance (N2-01)

The closed card shows, beside each team's chance, **the model's score**: its home margin and
total read as two scores, rounded (one decimal where rounding would tie or flip the side the
model has ahead). Once the game is final, the score sits above the model's score. The
model's score is not a separate prediction: it restates the model's spread and total, and its
miss is shown beside the market's in the same games (`history.json`'s `score_miss`). So far
this season the market's lines have been the closer ones.

Under the bar the card shows the spread and the total, the market's beside the model's. The
model's side appears only where its backtest gate is open, as in the opened game. The card
also shows our record this season in each team's games (winner picks and the model's
over/under side), each team's likeliest touchdown scorer, and two buttons. **TD scorers**
opens both teams' touchdown lists. **Team history** opens each team's record this season and
in the 2016-2025 backtest, on winners, the total side and the spread side, with its last five
games. **Past weeks** shows each earlier week's full prediction cards as they stood before
kickoff, with the finals and how each call went. `engine/nfl_archive.py` keeps the last
`week.json` of each week in `app/data/weeks/<season>-<type>-<week>.json` (weeks 6-15 were
backfilled from git history with `python engine/nfl_archive.py --backfill`), and each run
fills in late finals. A past card leaves out the team records and the history sheet, which
run to today. A week with no archive shows the pick-log summary and says why.

Ours beside the market. A finished game's card grades three picks on the final - ours, the
market's favourite (its no-vig chance logged before kickoff) and the model alone - and shows
our predicted score beside the final with how far off it was. Each past week's header adds
the market favourites' record, how often our pick was the market's side, who was right where
the model alone and the market differed, and the average score miss; each team's record in
the closed card adds the market favourite's beside our winner picks (`history.json`, from
the pick log). Every paid odds answer is kept in `data/odds_history/` (F1-04,
`shared/odds_history.py`), one file a day and kind.

Cards are complete. The owner asked for every piece of information on the card, so two
earlier slimming changes were reversed: the closed card shows each team's last-five dots
again (H1-03 had moved them into the opened game), and finished games keep their full card
in their day (H1-04 had folded them into "Results so far"). The closed card also shows the
chance (the model alone and the market, for the pick), the moneyline with the best price,
and every alert. An opened game opens every section at once, with one switch to fold them
all, remembered per phone.

**Shortlist (H1-01).** A star on a game's pick (in the opened game), on a scorer and on a
ticket puts it in one list, opened from the ★ pill on Week, TD and Parlays. Each row shows our
chance now (and when starred, if it changed), the price, the player's status and kickoff; a
ticket shows its stake box, and one rebuilt by a later run says so. Spread and total picks
have no star, since they are not labelled bets. The list's top repeats the data's own
sentences on how hard the market is to beat. Stars belong to one week: another week's are
cleared with a notice. They stay on the phone, or for the open page if storage is blocked.

Is a team's record worth leaning on? A pre-registered test (`experiments/team_split_test.py`,
run once) asked whether a team's record in 2016-2020 predicted its record in 2021-2025. On
totals, winners and the spread, it did not. The card's sentence is built from that result
file, so the records are shown as history, not as a reason to bet a team. (The test could
only have seen true team differences of about 5 points of hit rate or more.)

## First touchdown

The owner asked for the likeliest side to score the game's first touchdown. Each game card has
one row for it: **First TD: KC 58% · LV 41% · no TD 0.6%**, the likelier side first, and under it
how often the likelier side scored first in past games given a chance like this one.

- **The data.** `nfl/engine/nfl_first_td.py` reads nflverse's play-by-play (the file the coaching
  rows read) into `nfl/data/first_td.csv.gz`: one row a game with the side that scored the first
  touchdown (offence, defence or special teams, as the bet is settled), its team and its quarter,
  or blank when nobody scored one. A game is kept only if it is over and its first touchdown is the
  first play on which a side's running score rose by six or more; all 7,497 games of 1999 to 2026
  week 15 checked out. The `sync` mode refreshes it (every season with `full`), and each predict run
  refreshes this season after the coaching rows (one more ~19 MB download of the same file).
- **The chance.** From the market's spread and total: each side's expected points, a chance of no
  touchdown that falls as the total rises (`exp(-k * total)`), and the home side's share of the
  first touchdown as a logistic curve in log(home points / away points). Fitted on the first
  touchdowns of 2003 to last season, as the test fitted each season. A game to come uses the run's
  lines (the books' consensus, else the schedule's posted line); a game under way or over keeps the
  chance logged before kickoff (`first_td` in the pick log; a pick logged before this row existed
  gets it from the lines logged with it), and a final one is marked ✓ or ✗ once its play-by-play
  is on file.
- **The test** (`experiments/first_td_test.py`, registered and run once on 2026-12-23; result in
  `first_td_test.json`). Two arms against a constant home share, walk-forward on 5,431 games of
  2006-2025: the market's lines, and our own model's margin and total (no price). Both passed, in
  2006-2015 and 2016-2025 alike: log loss 0.71795 for the constant, 0.69952 for the market's lines
  (interval -0.0253 to -0.0115), 0.70176 for our model's. The market's lines had the lower log loss,
  so they are what the card shows. Calibration: the likelier side was given 60.4% on average and
  scored first 59.5% of the time; in the top bins it ran a little high (given 60-65%, it scored
  first 58.7%; given 65% or more, 67.5% against 70.8% given), which is why the card prints its own
  bin's record beside the chance rather than the chance alone. 2026 to date (224 games): given
  58.9%, scored first 58.9%.
- Every number on the row is read from `week.json` (the game's `first_td` and the week's
  `first_td` record, built from the result file). This is a chance, not a price: no first-touchdown
  odds are bought, and nothing here is called a bet.

## Same-game tickets

Each game still to come gets four same-game parlays - small, rookie, medium and large - built
by a pre-registered rule, `nfl/engine/nfl_sgp.py` (sgp-v1; its docstring is the rule, and a
change to it is a new version measured beside this one). Every leg is from that one game:
a team to win (the pick's blend), the spread and the total (the market's no-vig chance at
the consensus prices), and a player's anytime touchdown (the touchdown model, if he plays).
A rookie leg is a touchdown leg on a player in his first NFL season.

- **The chance** shown is the product of the legs' chances. Legs in one game are not
  independent, so the backtest measures how often each kind actually landed beside it.
- **The est. payout** is the product of the legs' consensus single prices, marked est.:
  Stake's bet builder prices correlated legs below it, so v1's words call it an upper bound.
  It is not one (`nfl_sgp.EST_ERRATUM`, found after the rule was fixed and shown beside those
  words): legs that pull against each other can be priced above the product, and Stake's
  single prices are not the consensus - so it is an estimate either way. The exact payout is
  the price Stake quotes for the slip, typed in by hand.
- **Anytime-touchdown prices** are bought per game from the-odds-api's per-event endpoint
  (one credit a game): early, by the first run within `nfl_odds.TD_EARLY_DAYS` of
  kickoff for a game with none on file (the books post these props early in the week; each
  round's fetch log counts how many early calls found them posted). A game whose books had
  not posted yet is asked again once its entry is `nfl_odds.TD_EARLY_RETRY_HOURS` old, while
  it is still outside its window, up to `nfl_odds.TD_EARLY_TRIES` early calls - the first
  run within those days of a Sunday game is Monday's, before the app lists that week, so one
  call could miss the books by a day and leave the lists unpriced until the eve of the game
  (a review found this; the fetch log counts the retries too). Then again within
  `nfl_odds.TD_WINDOW_HOURS` of kickoff, at most once in `nfl_odds.TD_STALE_HOURS` - never once
  the game has started, and never below `nfl_odds.TD_RESERVE_CREDITS` credits left, so the
  lines are bought first. A price is matched to a player only by an exact or strictly
  normalised name of that game's own rosters. A player with no safe match has no price, and
  the reason is shown.
- **The odds beside each scorer**: every touchdown candidate in a game's lists carries his
  anytime-TD price - the consensus and its decimal, the chance it implies with the books'
  margin left in, the best price and its book, how many books and when it was seen - or why
  there is none. It is the books' consensus, not Stake's, so it is marked est.; the touchdown
  model's chance has never been measured against these prices (none from past seasons is on
  file), so a gap between the two is not an edge. A pick logged before kickoff keeps the
  price it was logged with.
- **The odds key's budget**: the key is shared with the MMA card, on the free tier's
  `nfl_odds.FREE_TIER_CREDITS` a month. `python nfl/engine/nfl_odds.py --budget` replays the
  runner's own slots over the last full season with exactly these purchase rules and prints
  each month's credits - lines, touchdown window, early touchdown calls - beside the most the
  other engines on the key were seen to spend in a month and the reserve, and what is left.
  It is an estimate: every call is assumed answered, every early retry is counted as if no
  book posted early (the most the rules can spend), and a manual refresh is not in it. The
  workflow test holds its busiest month and the reserve under the allowance.
- **The meters**, per kind: the history (`experiments/nfl_sgp_backtest.py`, replayed by the
  runner whenever a new final's box score is on file, its generated date shown) and the
  live record (tickets logged before kickoff, graded from the box score). The history has
  no past touchdown prices, so its return is shown as missing with that reason. In the
  history a touchdown candidate is a player who took a snap, so it knows who was active;
  live, a pick who does not play is voided and the ticket graded on its other legs.
- **In the app**: each game's detail has a Parlays section, and the Parlays tab lists every
  game's tickets with each kind's meters on top - the history and this season live, the live
  return marked est. Every figure there is read from week.json, and a missing one carries the
  payload's reason. Each ticket has a box for the odds Stake's bet builder quotes for that slip
  (decimal, or American with its sign) and the amount: the app shows the exact payout and
  profit from them, and the fair odds at the product chance, with the note that the chance
  assumes independent legs. What is typed stays in the phone's own storage and is never sent.
  With v2 live, the tab lists the confident games first, each with the pick and the two bars
  its tickets were built with; a game whose tickets share one reason (not a confident game)
  says it once, with its pick and chance, in a list under them. On top are v2's four meters -
  the history's share of games built beside its hit rate - then the two numbers in the rule's
  own sentence with the DEV figures that chose them, the whole grid with SMALL the other way
  and v1 on the same games (all report-only), and v1's meters in a fold marked retired. A
  game's v1 tickets logged before v1 was retired are folded under its v2 ones, read beside
  v1's own history.
- **The odds in the app**: every touchdown candidate in a game's lists and on the TD tab shows
  the books' anytime-TD odds, marked est., and the chance they imply beside the model's - or
  the payload's reason, said once above a list that has none for one reason - with
  `caveats.td_odds` beside them. Under his name, in plain text rather than a tooltip a phone
  never shows, is where the price came from: how many books quoted him (a single book's price
  says in words that it is not a consensus), the best price, marked est., and when it was
  seen, so a price bought early in the week shows its age. A ticket's touchdown leg shows the
  implied chance too.
- **v2** (`nfl/engine/nfl_sgp2.py`, sgp-v2, pre-registered while v1 stays as it is and is
  measured beside it): tickets only in confident games, result legs only on the pick's side,
  and touchdown legs only for players the model rates very likely, SMALL taking the pick's own
  best scorer first. Its two numbers - how confident a game must be, and the touchdown chance a
  player needs - were chosen once from the rule's pre-registered grids on its DEV seasons alone
  (`experiments/nfl_sgp2_backtest.py --choose`, which writes them into the rule with the date
  and the figures that chose them) and are measured untouched on the seasons after. Its
  history (`nfl/data/sgp2_backtest.json`) is refreshed by the runner as v1's is, never
  re-chosen, and reports beside v2 the whole grid, v1 on the same games and SMALL with the
  game's best scorer instead. As in v1 it has no past touchdown prices, so its return is
  missing with that reason, and it carries v1's known bias. Two things found after the rule
  was fixed are said beside the choice in the payload's own words, the rule's words left as
  registered: its sentence that the hit rate always rises as the bars rise is a claim about
  the data, counted against DEV's own grid (`chosen.rises`; the choice does not rest on it),
  and "untouched" covers the two numbers only - SMALL's taking the pick's own scorer first was
  motivated by a statistic whose seasons overlap the seasons after
  (`nfl_sgp2.UNTOUCHED_NOTE`, also beside SMALL's table and SMALL the other way).
- **v2's two numbers, replaced by a test (2026-12-22).** The owner proposed a pair off the
  grids - games at 72.5% or more, TD legs at 27.5% or more - against the pair DEV chose (65%,
  45%). One pre-registered test (`experiments/sgp2_pair_test.py`, plan and sha256 committed
  before it ran, run once; result in `sgp2_pair_test.json`) compared the two by the rule's own
  objective on 2014-2025 pooled, and the proposed pair won, so it ships (`nfl_sgp2.PAIR_TEST`).
  Its figures and the replaced pair's are in the payload's `chosen` block and the app's
  Parlays tab, read from the data. For the shipped pair 2014-2025 chose the numbers, so only
  the current season is untouched; the rule's docstring keeps its registered words and the
  payload says what chose the pair.
- **Live, v2 builds the tickets** (`nfl_predict.LIVE_VERSION`): each game still to come gets
  v2's four from its pick, the pick's chance and the same legs v1 reads, logged before kickoff
  as sgp-v2 with the two numbers they were built with. A game that is not confident shows its
  four tickets unbuilt with the one reason. v1 is retired: it builds no new ticket, but every
  v1 ticket logged before kickoff stays in the log as it was logged and is graded by its own
  version's rule, beside the game's v2 tickets. week.json's `sgp` block is v2's - its history,
  the chosen pair and the whole grid, its live meters and its rule's sentences - with v1's
  history and live meters under `sgp.v1`, labelled retired.
- **The stake box's fair odds know that same-game legs move together (C1-01).** A ticket's
  chance on the card is still its legs' chances multiplied together. The stake box's fair odds
  use a small map per ticket kind that adjusts that product by the pairs the ticket holds
  (a scorer with the OVER or the UNDER, with his own team's result or the other team's, two
  scorers): `nfl_sgp_links.py`, fitted on v1's 2014-2019 replay by a pre-registered test
  (`experiments/sgp_links_test.py`, run once; result in `sgp_links_test.json`) that it passed
  on 2020-2025 and was not worse on the 2026 live tickets. The map's numbers are read from that
  file. A ticket whose touchdown leg has no team keeps the product line, with why.
- **v3's MEDIUM, judged on Stake's own quotes (C1-02).** `nfl_sgp3.py` changes MEDIUM only:
  its scorer from the pick's team and the OVER unless the UNDER is clearly likelier. It is a
  shadow: where it differs from v2's MEDIUM, its slip is shown under v2's with a second odds
  box, logged and graded with the pick, and never counted in v2's meters. A pre-registered
  test (`experiments/sgp3_medium_test.py`) set its bar once from the 2014-2025 replay
  (`sgp3_medium_replay.json`); v3 replaces MEDIUM only if, over at least 15 games with both
  quotes typed before kickoff, the median of Stake's v3 quote over its v2 quote clears that
  bar. A linked slip lands more often, but Stake's builder may shorten it by more than that.
- **My quotes (C1-14).** Each quote typed in a stake box stays on the phone with the ticket's
  kind, est. payout, slip shape, game and when it was typed. The Parlays tab's "My quotes"
  shows, per kind and per shape, how many and the median of Stake's price over the est.
  payout (from five quotes); Copy puts them on the clipboard as a backup and as the file the
  v3 test reads. Nothing is sent anywhere.
- **When to place the bet (C1-11).** Each logged pick keeps the first prices it was made with
  (`first.first_prices`), so a pre-registered check (`experiments/price_drift_test.py`) can ask
  whether the pick's price shortens from the first price seen a day or more before kickoff to
  the close. It runs once 250 games have both; until then the Parlays tab's "Before staking"
  says how many are ready, counted from the data.
- **TD chances blended with the books' price, once tested (C1-05 with B1-01).** If B1-01's
  test (`experiments/td_price_blend.py`) passes, the tickets rank their touchdown legs on the
  same blend (`nfl_td_blend.py`), the model's own chance kept beside it; until then nothing
  changes.
- Nothing here is called a bet or an edge: the market is hard to beat, and a parlay
  multiplies the margin of every leg.

## The rules it keeps

- **Point in time.** Games are replayed in kickoff order. A game reads every team's and
  quarterback's state before kickoff, and shared state (the league scoring average) waits
  for a strictly later kickoff. `tests/test_nfl_features.py` hides every result from a
  kickoff onwards, rebuilds, and checks the features are identical.
- **Walk-forward.** Season S is predicted by models fitted only on seasons before S. The
  live week is predicted by the very object the backtest used for its season.
- **Logged before kickoff.** A pick is written to `nfl/data/prediction_history.json` while
  its game has not started and is frozen once it does. The live record grades only those
  picks.
- **Shown, not applied.** Injury reports appear under each game. The one structural input
  is the starting quarterback: if the schedule's projected starter is listed Out, the model
  uses the team's last starter instead, and the app says so.
- **Weather is left out.** The schedule records temperature and wind after the game, and no
  forecast was ever stored. *Since 2026-12-25:* the forecast is stored (`nfl_weather.py`) and the
  game total and the touchdown chances read it, though neither cleared its test (above); every
  card shows the forecast and says what reads it. The winner, the spread and the yards do not.

## Files

    nfl/engine/nfl_data.py        nflverse snapshot: sync + loaders (franchise codes, UTC kickoffs)
    nfl/engine/nfl_elo.py         Elo
    nfl/engine/nfl_features.py    one kickoff-ordered pass -> pre-game features
    nfl/engine/nfl_weather.py     game-day weather (Open-Meteo): the store, the inputs, the weather total
    nfl/engine/nfl_model.py       winner / margin / total models, market blend, walk-forward
    nfl/engine/nfl_backtest.py    protocol, metrics, confidence bands, value gate
    nfl/engine/nfl_odds.py        the-odds-api (ODDS_API_KEY) with cache; schedule lines as fallback
    nfl/engine/experiments/team_split_test.py
                                  N2-01: does a team's record split repeat? (registered, run once)
    nfl/app/data/history.json     past cards, per-team records, the model's score miss (nfl_export)
    nfl/engine/nfl_form.py        record and last five beside each team (with our call before each
                                  game) and beside each touchdown player
    nfl/engine/nfl_players.py     most valuable players and whether they play
    nfl/engine/nfl_td.py          anytime-touchdown model, walk-forward and live
    nfl/engine/nfl_props.py       passing/rushing/receiving yard projections
    nfl/engine/nfl_news.py        player news from public RSS feeds
    nfl/engine/nfl_sgp.py         same-game tickets: the pre-registered rule (sgp-v1), grading, meters
    nfl/engine/experiments/nfl_sgp_backtest.py
                                  the tickets' history -> nfl/data/sgp_backtest.json
    nfl/engine/nfl_sgp2.py        same-game tickets v2: confident games, the pick's side, likely
                                  scorers (sgp-v2; its two numbers chosen by a pre-registered test,
                                  experiments/sgp2_pair_test.py)
    nfl/engine/experiments/nfl_sgp2_backtest.py
                                  v2's history and its choice -> nfl/data/sgp2_backtest.json
    nfl/engine/nfl_predict.py     the weekly run: picks, tickets, log, grading, app data
    nfl/engine/nfl_export.py      app payloads and caveats
    nfl/engine/nfl_standalone.py  the offline single-file app
    nfl/engine/ncaa_data.py       college football (FBS), data only so far: sportsdataverse schedules
                                  and lines, ESPN's live board and teams (sync + loaders)
    nfl/engine/nfl_approach.py    coaching approach, data only so far: one row per team per game from
                                  nflverse play-by-play (pass rate over expected, red zone, fourth
                                  downs, pace, EPA), with each side's head coach, and one row per
                                  player per team-game for red-zone and goal-to-go carries, targets
                                  and touchdowns; the measurement plan is in its docstring (sync +
                                  loaders)
    nfl/engine/nfl_first_td.py    which side scored each game's first touchdown, from nflverse
                                  play-by-play -> nfl/data/first_td.csv.gz, and the chance of each
                                  side scoring it (shipped by experiments/first_td_test.py)
    nfl/engine/probe_lines.py     A1-02's one-off probe of past opening and closing prices (stopped;
                                  see "What was tried and not shipped")
    nfl/engine/probe_qb.py        F1-14's probe, Weeks 16-17 of 2026: on the dispatcher's runs before
                                  a kickoff window, the quarterbacks ESPN names for each game about to
                                  start (names only) -> nfl/data/qb_probe/; its report decides whether
                                  a "QB differs from the projection" flag is wired (90% or more)
    nfl/data/                     snapshots (games, team games, QB games, injuries, approach and
                                  approach players, first touchdowns), odds cache, pick log
    nfl/data/ncaa/                college snapshot: schedule and lines per season, teams, the live week
    nfl/app/                      the phone app (PWA)
    .github/workflows/nfl.yml     runner: predict / sync / backtest / ncaa-sync, on a schedule in season

## Running it

    pip install -r engine/requirements.txt
    python nfl/engine/nfl_data.py --full      # rebuild every season's snapshot
    python nfl/engine/nfl_predict.py          # sync this season, predict the week, write the app
    python nfl/engine/nfl_backtest.py         # the walk-forward report
    python nfl/engine/nfl_odds.py --budget    # the odds key's monthly credits, replayed (no call)
    python -m pytest nfl/engine/tests

On GitHub, the **NFL predictions** workflow runs `predict` ahead of every game day during the
season - Tuesday mornings, Thursday afternoons and Sunday mornings among them, and a Wednesday
run for a Wednesday night or Thanksgiving game - and commits the app data. The Thursday and
Sunday runs buy fresh prices (3 credits each). Run it by hand from the Actions tab with
`refresh_odds` to price the slate now.

Data: [nflverse](https://github.com/nflverse) schedules with closing lines, team and player
statistics, and injury reports. For entertainment and analysis, not betting advice.

## What refits automatically, and what never does

Library versions are pinned exactly in `engine/requirements.txt` (G1-15), so a library release cannot change a fit by itself; a version bump is its own pull request.

- **Refitted on every predict run** (`nfl_predict.py`): Elo, rebuilt from the results on file; the winner,
  margin and total models and the blend, walked forward season by season (`nfl_model.walk_forward`: the
  blend learns from out-of-sample predictions); the touchdown and yards models (`fit_live`); the
  first-touchdown chance (`nfl_first_td.live`, on 2003 to last season, its form fixed by its test).
- **Never refitted automatically:** the same-game ticket rules and their constants (v2's pair), the
  confidence bands' cut points, the TD-price and credit rules (`nfl_odds.py`), and every feature list.
  Each changes only through a registered test and a pull request.

## Betting history: spread, total, first touchdown (the owner's)

Each game to come shows a bet board on its front: the moneyline, the spread
and the total, each side as a tile with its price and what $100 wins at it
(the moneyline at the best price on file, its book named, with our chance and
the market's; the spread and total at the typical price across the books),
our pick marked, and the model's own line beside the spread and the total.
On the spread and the total our pick is the side the model's own line agrees
with (the owner's choice, 2026-12-24), shown before its gate opens too, with
the backtest's record for that side at a gap like this one's (week.json
line_record) and the win rate the tile's price needs; read it as a lean.
A final - this week's and every past week's card - keeps its board with the
last prices on file before kickoff, graded on the score at the line each tile
shows: the side that paid is marked Won ("$100 won $X"), the other "$100
lost", a push gives the stake back on both, and our pick says won, lost or
push (the owner's, 2026-12-24). The row notes put the final beside the
model's line: the score, the margin, the total points.

The Teams tab opens on "Against the line": three boards (Spread,
Over/under, First TD) ranking every team by its rate this season, each
row with its record, the rate as a bar, the last five, and a dashed line
where the league average falls. Tap a team for its splits, this week's
line from its own side, and every game. The front of every game card
shows both teams' three records with their rates, and a link to the
boards; the choice of board is kept on the phone.

Each opened game card has a section, "Betting history · spread, total,
first TD", with both teams' records this season: against the closing
spread (with home, away, favourite and underdog splits, and how far past
the line they finished on average), over-under against the closing total
(and their average combined score beside the average line), and how
often they scored the first touchdown. Each record shows its rate
(pushes left out), the last five results as marks, and a game-by-game
list. One line gives the league's own rates to read a team's against.

It comes from nfl/engine/nfl_trends.py on each weekly run (week.json
"trends"): nflverse's closing lines and the play-by-play's first
touchdown, games played before the run only. The same records are
written to nfl/TRENDS.md, a page to read on GitHub. A game with no line,
or whose play-by-play is not on file yet, is left out of that record and
counted as such.

It is history, never an input to a pick, and the card says so: what a
team did against past closing lines is already in the price of its next
game, so a hot cover streak is not an edge by itself.

## Quick view (the owner's)

Above the week: **All · Today · Tomorrow · 7 days** and **High confidence** (`DESK.quickBar`, shared
by the three apps). High confidence keeps the Strong and Solid tiers, each with its measured record
(`week.json` tiers), and sorts the games still to play by the picked side's best moneyline on file,
the biggest payout first, with its book; a game with no price goes last. A bigger payout means the
market rates the pick less likely, and the note says so.

**Upsets** (the owner's: "high paying underdogs with a decent chance to pull an upset"): beside High
confidence, the underdogs the market pays +150 or more on (decimal 2.5, the best price on file) that
our shown chance gives 30% or more - never the draw - the biggest payout first, with ours, the
market's and (NFL) the model alone's chance side by side. `DESK.isUpset`/`upsetRule` hold the bar;
the app's `upset_record` (a registered test of how such underdogs have done) overrides it and its
sentence shows under the list; until it is on file the list says it is not measured yet. The note
says most still lose and the market is hard to beat.

The past record (`week.json` `upset_record`, from `nfl_export.upset_record`): the pre-registered
`engine/experiments/upset_record_test.py` replayed the filter over the 2016-2025 seasons, before the
app logged anything, with the blend's walk-forward chance and nflverse's **closing** moneyline (one
price per side; the live filter sees the best pre-match price). It carries the picks, how many won,
our mean chance and the market's beside the share that won, and the flat 1-unit return with its
bootstrap 95% interval, and one sentence built from those numbers by `shared/upset_record.py` (never
typed in the app), ending "The market is hard to beat." It is descriptive: it ships whatever it says.
Until the result is on file every number is null with a `reason`.
