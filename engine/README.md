# MMA Prediction Engine v4

Ensemble fight predictor over 8,229 UFC fights (2000-11-17 → 2025-12-06),
converted from `MMA_predict_v4_full.ipynb` into a runnable script.

## Running it

```bash
pip install -r engine/requirements.txt
python engine/predict_card.py
```

Edit the **USER SETTINGS** block at the top of `engine/predict_card.py` to set
`EVENT_NAME`, `EVENT_DATE`, `FIGHT_CARD` and `FIGHT_CONTEXTS`, then re-run.
Give every fight its weight class as `'division'` in `FIGHT_CONTEXTS`
(`'lightweight'`, `"women's flyweight"`); without it the division is taken
from the fighters' last bouts when both were in the same class, and the fight
is refused as NO DATA when they were not (no training row has an empty
division, so there is no honest row to build).
Each run appends its picks to `engine/data/prediction_history.json`.

Each card fight is predicted from the same code that built every training row:
the fight becomes a row with no result after the archive (`pending_rows.py`)
and goes through `feature_frame.build` (`live_rows.py`), so the live features
are the training features (`tests/test_live_rows.py`,
`tests/test_live_rows_engine.py`, `experiments/live_parity.py`). A fight the
pipeline cannot build - a debut, a name two fighters share that the division
does not settle, a fight with no division whose fighters last fought in
different classes - is reported as NO DATA with the reason, never guessed.

A full run takes a few minutes. Set `RUN_OPTUNA = True` for hyperparameter
tuning (much slower); it defaults to pre-tuned parameters.

## Configuration

Secrets and paths come from the environment — copy `.env.example` to `.env`:

| Variable | Purpose |
| --- | --- |
| `ODDS_API_KEY` | [The Odds API](https://the-odds-api.com/) key. Without it the engine still predicts, but the odds / edge / value columns stay empty. Free tier is 500 credits a month; a credit is `markets x regions` and this engine asks for one of each, so that is 500 real calls. Verify a key with `python3 engine/check_odds.py`, or the `check-odds` workflow mode. Prices are cached in `data/odds_cache.json` and a fully priced card makes no request at all; set `ODDS_REFRESH=1` to fetch anyway. |
| `ODDS_PROVIDER` | Which odds service the key belongs to. Defaults to `the-odds-api`; see `engine/odds_provider.py` for the table. A provider whose response shape has never been read is marked unverified and says so when used. |
| `UFC_CSV` | Override the fight-history CSV path. |
| `PREDICTIONS_LOG` | Override the prediction log path — useful for test runs you don't want recorded. |

**Never hardcode the API key.** This repository is public.

## Model

Win probability is an ensemble of LogisticRegression + RandomForest + XGBoost
with Platt calibration, on a 70/15/15 temporal train/cal/test split. Separate
heads predict method (KO/TKO, Submission, Decision) and round.

**Corner symmetry.** The red corner is the favoured fighter on most cards and
wins 58% of bouts, so a model fitted on fights as listed learns corner
identity along with the fighters. The winner models are fitted on every fight
twice - as listed, and with the corners exchanged and the label flipped - and
the ensemble output of a fight is the average of e(red, blue) and
1 - e(blue, red), which is then Platt-calibrated. The ensemble is exactly
symmetric; the calibrator, fitted on the calibration block as listed, keeps a
small red-corner prior (platt(0.5) = 0.53 in the current build, against a
calibration-block red win rate of 0.555), so the final probability of the
same fight listed the other way round is not exactly 1 minus this one. The
swapped live row is built by `live_rows.py` (`corner_swap.py` holds the
training-side twin); `tests/test_symmetry.py` proves it equal to the swapped
training row on every feature for the last archived event, and on earlier
dates equal to the exact mirror of the listed live row, the two orientations
carrying the same pre-existing rating-replay drift.

Measured walk-forward on 5,897 priced fights against the same recipe as
listed (`experiments/symmetry.py`, pre-registered; `experiments/symmetry.json`
holds every number): model-only log loss 0.6441 -> 0.6301 (-0.0140, interval
[-0.0199, -0.0074] at the family-wise level), accuracy 62.1% -> 63.1%, and
the 0.75 market blend 0.6064 -> 0.6034 (-0.0030). Read beside it: on 2020+
priced fights -0.0045 [-0.0104, +0.0014], blend -0.0005; the headline gain is
front-loaded in 2011-2016 where training sets were small (1,239-3,201
fights). Two honest caveats. The priced set is every predicted year that
`data/odds.csv` prices - 2011-2024 and 2026; **no 2025 fight is priced**
(`odds.csv` carries closing lines and no source closes 2025; only opening
lines exist, kept apart in `opening_odds.csv`), so 2025 enters the
all-fights, model-only secondaries alone - where the shipped arm is 0.0009
*worse* than the baseline (0.6444 vs 0.6435 on 513 fights). Scored once
with the OPENING line as the market (`opening_odds.csv`, 217 of the 513;
a secondary, not the bar, since an opening line is a weaker forecast and
the blend weight was fitted on closing lines): model-only 0.6516 -> 0.6406
(-0.0110, interval [-0.0406, +0.0172] - it crosses zero), blend 0.6038 ->
0.6038 (+0.0000).
And the gain is front-loaded, as above: on all fights the shipped arm is
worse in 2023, 2025 and 2026 and better in 2024. The production-regime
expectation is small and uncertain, not the headline. Three features count a
fighter's earlier appearances *in that corner* (`data_sparsity_diff`,
`career_damage_diff`, `career_damage_level`), which is corner identity by
another name; the audit of every feature is
`experiments/symmetry_mirror_audit.csv`.

The shared harness, `experiments/model_compare.py`, now fits this shipped
recipe by default (`predictions()`, cached as `baseline_symmetric`; the
arm-B code is imported from `symmetry.py`, not re-implemented) and keeps the
recipe as listed reachable as `predictions(recipe="legacy")`, cached as
`baseline_legacy` - the file ideas #3-#7 were measured against, renamed, its
hash untouched. The two caches are keyed by different protocol strings.
Later ideas pre-register their PRIMARY bar on `model_compare.decision_set`
(the fights whose training set held at least 4,000 fights - 2018 onward, the
regime production is in), with every predicted year as a secondary: that is
the lesson of the front-loaded gain above.

The engine's own diagnostic printouts, held-out test set (SECTION 6: the
full feature set, the winner scaler fitted on the rows as listed because the
method and round heads share it, a four-model average that includes the MLP
- so neither the old recipe nor the shipped one, and the printout says so;
`experiments/symmetry.json` is the number to believe):

| Target | Accuracy | Brier | Log loss |
| --- | --- | --- | --- |
| Win (before symmetry, same machine) | 63.0% | 0.226 | 0.645 |
| Win (current) | 64.5% | 0.220 | 0.629 |
| Method | 49.3% | | |
| Round | 57.2% | | |

The SECTION 9 walk-forward printout (expanding window, 2015-2026, a quick
unweighted, uncalibrated ensemble) averages **63.0%** (61.6% before
symmetry), per-year 56.5% (2019) to 66.9% (2026). The higher figures this
file used to quote came from career statistics that leaked each fighter's
future (see `career_stats.py`); the walk-forward of
`experiments/model_compare.py` is the number to believe.

Seven automated leakage audits run on every execution (rolling-feature shifts,
pre-fight streaks, layoff dates, target columns, per-fight outcome stats,
time-travel correlation, Bayesian skill priors). All currently pass.

### Features

TrueSkill mu/sigma skill ratings with uncertainty, MMR, L3/L5 rolling averages
and momentum, age curves weighted by weight class, layoff and ring-rust
transforms, win/loss streaks, finish rates, durability, cardio, cage control,
submission defense, opponent quality (strength of schedule), damage
accumulation, weight-class movement, stance matchups, and fighter archetype
classification.

Optional per-fight context: home/away, cage size, altitude, short notice.

## Files

| Path | What it is |
| --- | --- |
| `predict_card.py` | The engine. Settings block up top, everything else below. |
| `compare_fighters.py` | Debug helper — side-by-side fighter stats. Needs an interactive session that already ran `predict_card.py`. |
| `data/UFC_with_mmr_rebuilt_dedup.csv` | Fight history, 130 columns per bout. |
| `data/prediction_history.json` | Logged predictions and running accuracy. |

## Name resolution

The engine refuses to predict a fighter it cannot identify. It will **not**
substitute a similar name or fall back to invented "average fighter" stats.

Resolution order: curated alias → exact match → all-tokens match → unique
surname → high-confidence typo. A typo is only auto-accepted at
`FUZZY_AUTO_ACCEPT_RATIO` (0.90) **and** when the surname matches exactly, so a
wrong first name can never pull in a different fighter. Anything else returns
`NO DATA` with ranked suggestions.

Settings live in the USER SETTINGS block:

| Setting | Default | Effect |
| --- | --- | --- |
| `STRICT_NAMES` | `True` | Refuse unidentifiable fighters. Off = best guess with a loud warning. |
| `FUZZY_AUTO_ACCEPT_RATIO` | `0.90` | Typo acceptance threshold (surname must also match). |
| `FUZZY_SUGGEST_RATIO` | `0.60` | Threshold for "did you mean...". |
| `MIN_FIGHTS_FOR_PREDICTION` | `1` | Refuse fighters with fewer recorded bouts. |
| `LOW_DATA_FIGHT_COUNT` | `3` | Below this, predict but flag as thin data. |

If a fighter is simply spelled differently in the dataset, add a mapping to
`data/fighter_aliases.json` rather than loosening the thresholds:

```json
{ "Bones Jones": "Jon Jones" }
```

## Tests

```bash
pip install pytest
python -m pytest engine/tests/ -q
```

23 tests covering resolution, refusals, ranking, aliases and search. They run
against the real fighter list from the CSV, not a fixture.

### New pre-registered tests (G1-01)

A test registered from 2026-12-23 on, in any sport, is written on
`shared/prereg_v1.py`: its plan stays in its module docstring, and the
helper pins the plan with the helper's own sha256, fingerprints each input
(read from git at the registration commit when a workflow rewrites it),
refuses a moved plan, a moved input, a changed helper, a second run and, for
a forward test, a run before its end date, and writes the verdict in one
layout. Tests finished before it keep their own guards and are never moved
onto it; a change to the helper is a new file (`prereg_v2.py`). The helper's
docstring also holds the rule for secondary gates (G1-04: no gate on a parlay
profit figure; each gate states its null failure rate, 20% at most) and the
placebo and canary arms for feature tests (G1-19).

## Data pipeline

`sync_kaggle.py` pulls [the upstream dataset](https://www.kaggle.com/datasets/neelagiriaditya/ufc-datasets-1994-2025)
and merges fights newer than the local file.

```bash
python engine/sync_kaggle.py inspect        # report upstream schema, change nothing
python engine/sync_kaggle.py sync --dry-run # report what would be added
python engine/sync_kaggle.py sync           # merge, rate, back up, write
```

Run `inspect` first. If upstream column names differ, fill in `COLUMN_MAP` in
that file rather than letting it guess.

It also runs as a GitHub Action (`.github/workflows/update-dataset.yml`),
weekly and on demand — Actions → Update UFC dataset → Run workflow, which works
from the GitHub mobile app. Needs a `KAGGLE_API_TOKEN` repository secret.

### Fight-week card check (F1-11)

The card is typed by hand, so a bout can change after the prediction. Once a day in fight week,
the dispatcher starts a `check-card` run (`check_card.py`, 0 credits). It compares the card with
the odds API's free event list and the event's Wikipedia page, matching names as the odds code
does. It flags only two things: one of our fighters listed against someone else, or a bout
missing from the event list on two checks at least 12 hours apart. A flagged bout shows
"Changed since the prediction" in the app. The flags go to the issue "UFC card changed since the
prediction", and every check is kept in `data/card_check.json`. After four cards it will be
measured against the post-event record of changes (`fetch_fight_changes.py`): the share of real
changes flagged before fight day, with at most one false alarm per card.

### Early-week and sharp-book prices (D1-01, D1-04) - switched off

Every paid UFC answer is kept in `data/odds_history/` (F1-04), each book's price with the time
it was seen, and from D1-04 each bout's spread across the books (the `-spread` day files: the
standard deviation of the books' no-margin chances). Two more prices are built and **switched off
until the owner turns them on** with repository variables (Settings -> Secrets and variables ->
Actions -> Variables):

- `UFC_EARLY_ODDS=on`: the Monday sync buys the coming card's price once (`early_odds.py`,
  1 credit a card week), so each card has an early-week and a fight-day price from the same
  source. It buys nothing below 100 credits left (the NFL engine shares the key) or when the
  month's credit plan does not cover it. Every card week gets a row in `data/odds_snapshots.csv`
  for each snapshot: bought, or why not.
- `UFC_SHARP_BOOKS=on`: the UFC call names the US books plus Pinnacle and the Betfair exchange
  (`odds_provider.ufc_plan`). Those two go to the ledger only: the best price and the median that
  every pick, edge, blend and parlay reads stay the US books' (`odds_cache.parse_events`). The
  billing rule this relies on - a named list of up to ten books costs one credit - is not
  confirmed, so the first call checks its own cost and Pinnacle's coverage of the card, and goes
  back to `regions: us` for good if it billed more than one credit or Pinnacle priced under half
  the bouts (`data/sharp_books_check.json`). The US book list is re-read once a quarter.

Registered before any of these prices existed: `experiments/line_move_test.py` asks, once 800
bouts have both snapshots, whether the line moves between Monday and fight day in the direction
the model disagreed with Monday's price. `--count` says how far along it is.

### While Kaggle lags

The Kaggle dataset stopped at 2026-08-08, and UFCStats answers scripts with a
JavaScript challenge. So the sync then runs `sync_wiki.py`, which reads every
UFC event after the archive's last date off its Wikipedia page. Each bout is
added as a **provisional** row (`fight_id` starting `wiki_`), holding the
result only: winner, method, round, time, scheduled rounds, title flag and
division. There are no strike statistics. Each fighter keeps their own name, id
and rating series. The rows are rebuilt on every run and dropped as soon as
Kaggle has the bouts.

```bash
python engine/sync_wiki.py sync --dry-run   # what would be added (network)
python engine/sync_wiki.py measure          # replay the archive's last events (offline)
```

`measure` cuts the archive before its last 8 events and rebuilds them from
Wikipedia, then compares the two:

- winner, method, round, time and division: 96 of 96;
- fighters on their own id: 157, and the other 35 correctly treated as debutants;
- pre-fight ratings: identical.

### Statistics for the provisional rows

`sync_greco.py` fills the strike, takedown and control columns that the
provisional rows lack, and that 145 Kaggle rows of late 2025 never received.
The figures come from [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats),
which scrapes UFCStats into CSV files every day. The regular sync runs this
step after Kaggle and before Wikipedia, so a card that the Wikipedia step adds
gets its statistics on the next run.

```bash
python engine/sync_greco.py check            # gate (a) only, writes nothing (network)
python engine/sync_greco.py sync --dry-run   # what would be filled, and why the rest is not
python engine/sync_greco.py sync             # fill, back up, write
```

- **Pinned.** Each run reads all four files at a single commit of the source.
  By default that is `sync_greco.PINNED_SHA`
  ([`32a944381ee622963a979cc40fa6a9c12d401f4e`](https://github.com/Greco1899/scrape_ufc_stats/tree/32a944381ee622963a979cc40fa6a9c12d401f4e),
  the source's data refresh of 2026-12-13). `--ref latest` resolves the
  source's newest commit to a SHA instead. The workflow passes `latest` unless
  its `greco_ref` input names a commit. Every row the step writes records the
  commit it came from.
- **Gate (a)** runs on every run. The source must reproduce the archive's own
  Kaggle statistics on 99.9% of the count cells, over the 300 or more most
  recent bouts that both hold. If it does not, nothing is written.
- **The newest bouts.** Gate (a) reads only bouts Kaggle also holds, and the
  scraper adds new events without scraping old ones again, so the source's
  newest 200 bouts are checked on every run as well: gate (b) must pass on
  98% of them, and their statistics must not shift from the archive's
  (`sync_kaggle.distribution_shift`). If either fails, nothing is written.
- **Gate (b)** checks each row before it is written:
  - control time fits inside the fight;
  - head + body + leg = distance + clinch + ground = significant strikes landed;
  - nothing landed exceeds what was attempted;
  - every round is present;
  - the result equals the row being replaced.

  A row that fails, or whose fighter does not resolve to the archive's fighter
  id, stays as it was, with its reason in the report.
- **What a filled row keeps.** A provisional row is replaced in place, and the
  new row keeps the provisional row's fighters (names and ids), ratings,
  records, result, date and event. From the source it takes the UFCStats fight
  and event ids (so a Kaggle catch-up carries the same `fight_id` and replaces
  the row), the real UFC corners, the referee and the statistics. The 145
  Kaggle rows are filled through `sync_kaggle.repair_blank_stats`, which never
  overwrites a value already present. A source bout the archive already holds
  (by `fight_id`) is never written again, and `sync_wiki.py` puts a full row
  back in its bout's place when Wikipedia moves a card by a day.
- **Never half-written.** The manifest is written before the archive, each
  through a temporary file and a rename. In the regular sync, the archive and
  manifest are copied before this step and put back if it fails for any
  reason.
- **Two traps in the source.** When UFC renames a card, the scraper keeps the
  rows filed under the old name. That leaves 124 round rows and 27 result rows
  under three event names that no longer exist, and the step drops them so no
  bout is counted twice. The source also keeps UFCStats' corners, while a
  provisional row puts the higher-rated fighter in red, so rows are paired by
  fighter, never by corner.

First run, at the pinned commit (2026-12-14):

- **Gate (a):** 12,684 of 12,684 cells equal on the 302 bouts of the last 24
  Kaggle events (2026-02-07 to 2026-08-08), and 353,724 of 353,724 over all
  8,422 bouts both hold.
- **Provisional rows:** 211 of 220 filled. In 72 of them UFCStats' red corner
  is the provisional row's blue. Gate (b) failed none of them. Nine stay
  provisional, each because a name does not resolve:
  - seven debutants whom Wikipedia and UFCStats spell differently, across
    eight bouts: Stanley/Stan Dorsainvil, Cameron/Cam Nelson,
    Joseph/Joe Kropschot, Christopher/Chris Ewert, Matthieu Letho
    Duclos/Matthieu Duclos, Eduardo Henrique/Eduardo Chapolin, and
    Mehemmedeli/Mahammadali Osmanli (twice, once against Ilimbek Akylbek
    uulu/Akylbek);
  - one bout of 2026-09-26, which Wikipedia records as Valesca Machado vs
    Melissa Amaya and UFCStats as Melissa Amaya vs Tina Black.
- **Kaggle rows:** 145 of 145 filled. They already held 244
  significant-attempt cells that the old sync rebuilt from a rounded accuracy,
  and these differ from UFCStats by up to 11 attempts. The repair never
  overwrites a value, so those cells stay as they are.
- **Known fault, left as measured:** in these 145 rows the old sync also put
  each position's accuracy (landed over attempted) in the
  `*_landed_{head,body,leg,dist,clinch,ground}_per` columns, which should
  hold the position's share of significant strikes landed (as they do on
  every Kaggle row since 2020). Those columns were already wrong before this
  step, and the repair does not change them, so they now disagree with the
  filled counts, one corner or both more than a point off: for head on 143
  of the 145 rows, and for clinch on 111. The grind feature reads the clinch
  share. The ship
  test below measured the archive in exactly this state, and recomputing the
  shares would change features no test has measured, so they stay until a
  test of their own does.
- **Ship test** (`experiments/stats_backfill.py`, pre-registered): intact
  minus blanked log loss of −0.0016 [−0.0083, +0.0050] on 914 fights, so the
  verdict is SHIP. The 2026 block on its own went the other way: +0.0121
  [−0.0001, +0.0271] on 108 fights.

### Data sources and licences

| source | what it supplies | terms |
| --- | --- | --- |
| [Kaggle: neelagiriaditya/ufc-datasets-1994-2025](https://www.kaggle.com/datasets/neelagiriaditya/ufc-datasets-1994-2025) | the archive's bouts through 2026-08-08 | see the dataset page |
| Wikipedia event pages | provisional results (`sync_wiki.py`) | see each page |
| [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats), at the commit recorded beside each row in `data/greco_backfill.json` (the first run's: [`32a944381ee622963a979cc40fa6a9c12d401f4e`](https://github.com/Greco1899/scrape_ufc_stats/tree/32a944381ee622963a979cc40fa6a9c12d401f4e)) | per-fight statistics for the rows listed in `data/greco_backfill.json` | [GPL-3.0](https://www.gnu.org/licenses/gpl-3.0.html) |
| Kalshi's public market data (no key) | a probe only (F1-08, `probe_kalshi.py`, mode `probe-kalshi`): its UFC markets, saved raw with a coverage and spread report in `data/kalshi_probe/`; no pick, price or app number reads it, and it would only ever be shown as "reference, Kalshi" | see Kalshi's terms |

What the probe found (run on 2026-12-22, `data/kalshi_probe/report.json`). Kalshi's fight-winner
markets cover 194 of 520 bouts in 2025 (37%) and 516 of 566 in 2026 (91%). The last quote before
each card was tight in both years: a median bid-ask gap of 1 cent, at most 2 cents in 2026. Kalshi
started part-way through 2025, so the fixed harvest rule (70% coverage) fails, and no 2025 "close"
file is made. There are 937 method markets since 2026-09, on 280 events. Comparing them with the
method price estimator would need its own pre-registered test. Settled markets past Kalshi's
cutoff (2026-11-02 at this run) are only in its `/historical` endpoints, which the probe also asks.

### The PFL card (P1-02)

The MMA app's Card tab has a UFC | PFL switch. The PFL side is `pfl_card.py` (mode `pfl`, run once a
day by the dispatcher at `PFL_HOUR`, no credits). Each run:

1. reads "List of PFL events" and this year's and next year's "<year> in Professional Fighters League"
   pages on Wikipedia, and lists every dated PFL event;
2. adds the PFL's new results to `data/world_bouts.csv.gz`, from the event pages or from the season
   page's section for an event with no article of its own. It only appends: a bout already on file
   (same date, same two fighters) is never changed, and nothing is dropped. Other promotions' results
   stay as of the last full `harvest-world`;
3. predicts the next event that lists bouts still to be fought, with the results model
   (`world_model.py`: fitted on every bout on file, both fighters' states as of today);
4. writes `app/data/pfl.json`. With no card announced it says why, and names the last event.

The UFC model cannot be used here: UFCStats has no PFL fights. The results model is shown because the
registered test P1-01 (`experiments/pfl_results_test.py`, run once) passed on PFL bouts. The app's
sentence about it, the picks band, the calibration table and any band where it has been too sure are
all built from that result file by `pfl_card.record_of`. It was never measured against prices, because
there is no PFL price history on file, and the app says so.

The statistics taken from Greco1899/scrape_ufc_stats, and the rows derived from
them, are licensed under the [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.html),
the source's own licence. The repository owner approved this licence on
2026-12-14. `data/greco_backfill.json` lists every such row by `fight_id`,
with the source commit it came from:

- `full_rows`: provisional rows replaced by full-statistics rows;
- `repaired_rows`: Kaggle rows whose blank cells were filled.

A Kaggle catch-up that replaces one of these rows removes it from the list.

### Ratings

Upstream has no rating columns, so new fights get them from `ratings.py`.
Two things were measured from the shipped data rather than assumed:

- **`mmr_pre == mu_pre - 3 * sigma_pre`, exactly** (max error 0.0 over all
  8,229 rows). MMR is the TrueSkill conservative rating, not a separate Elo.
- **The ratings were built with β ≈ 5.0**, not the `TRUESKILL_BETA = 4.17` that
  `predict_card.py` uses. Fitted against 13,725 consecutive-bout pairs, β=5.0
  and τ=0.2 reproduce 97% of updates within 0.05 of mu; β=4.17 has a median
  error 17× larger.

New fights continue each fighter's existing rating series instead of recomputing
history, so rows the model was trained on never move. Exact historical
reproduction is not possible from this file: same-day bouts have no recorded
order, and the dedup step appears to postdate the rating build.

## Measured performance

Backtest, walk-forward (retrains per year on all prior fights):

| year | 2022 | 2023 | 2024 | 2025 | **2026** |
| --- | --- | --- | --- | --- | --- |
| accuracy | 70.6% | 73.0% | 73.5% | 72.9% | **60.4%** |
| Brier | 0.186 | 0.182 | 0.178 | 0.187 | **0.241** |

Live, graded against real results (145 unique bouts, 2025-12 to 2026-06):
**59.3%**, Brier 0.264. See `grade.py`.

**The live number matches the 2026 backtest.** The model is not degrading in
production - 2026 is simply harder for it than any year since 2017. Comparing
live 59.3% against the 69.7% eleven-year walk-forward mean is the wrong
comparison; against 2026's own 60.4% it is in line.

### What the drop is not

`experiments/adjustment_ablation.py` scores each layer of the live stack on
the same bouts, with the model trained only on pre-cutoff data:

| variant | accuracy | Brier |
| --- | --- | --- |
| raw ensemble (LR+RF+XGB) | 58.5% | 0.2583 |
| + Platt calibration | 59.2% | 0.2688 |
| + context adjustment | 59.9% | 0.2597 |

All within 1.4 points. The adjustment layers are not the cause, and the raw
ensemble is just as miscalibrated (its 80-90% band wins 61.5%), so the
overconfidence comes from the base model rather than from anything layered on
top.

### What it looks like instead

Accuracy on the graded bouts, split by the less experienced fighter's prior
UFC bouts:

| prior bouts | n | accuracy |
| --- | --- | --- |
| 0 (debut) | 2 | 50.0% |
| 1-2 | 45 | 57.8% |
| 3-5 | 41 | 56.1% |
| **6+** | **53** | **66.0%** |

And 2026 has far more thin-history bouts than recent years: **27.7%** of 2026
fights involve a UFC debutant, against 16.5% across 2024-2025. So the harder
cases are both more common and much less predictable. On experienced matchups
the model still performs near its historical level.

### Recalibration was tried and did not help

`experiments/calibration_selection.py` picks a calibration recipe on 2025 and
confirms it once on 2026, so the recipe is not fitted to the period used to
judge it. Earlier runs that scored every variant directly on 2026 looked far
more promising; that gap is what selecting on the test set buys you.

| recipe | accuracy | Brier | ECE |
| --- | --- | --- | --- |
| no calibrator | 58.0% | 0.2343 | 0.112 |
| production (all history, C=1e10) | 59.4% | 0.2407 | 0.123 |
| best chosen on 2025 (all, C=1) | 59.1% | 0.2364 | **0.109** |

ECE 0.123 to 0.109 is not worth a production change, and on the 2025 selection
period the **uncalibrated** ensemble was the best calibrated of all (ECE 0.034),
so calibration was adding error there rather than removing it.

The reading: 2026 miscalibration cannot be fixed by refitting on pre-2026 data,
because the problem is that 2026 differs from everything before it. No
calibrator fitted on the past anticipates that. What would work is refitting as
results arrive - now possible, since `grade.py` closes that loop.

### Selective prediction works; the meta-model adds nothing

`experiments/meta_model.py` trains a second model on 2024 to predict whether
the base model's pick is right, chooses a variant on 2025, and looks at the
held-out period once.

On the 352 held-out bouts, accuracy over the top slice by each ranking:

| ranking | top 50% | top 30% | top 20% |
| --- | --- | --- | --- |
| no selection (58.0% base) | 56.8% | 57.5% | 60.0% |
| **the model's own confidence** | **69.3%** | **78.3%** | 81.4% |
| meta-model (GBM) | 68.2% | 75.5% | 82.9% |

**Skipping fights is worth far more than any modelling.** The base model is 58%
on everything and 78% on the third of fights it is most sure about.

**The meta-model does not beat sorting by confidence.** Its single largest
feature is `confidence` at 0.466 importance - it mostly rediscovers the sort.
Not worth the machinery.

Simple thresholds on the held-out period:

| rule | coverage | accuracy |
| --- | --- | --- |
| confidence >= 0.2 | 68.5% | 64.7% |
| confidence >= 0.4 | 43.8% | 72.7% |
| confidence >= 0.6 | 23.0% | 79.0% |

**Accuracy is not edge.** High-confidence picks are heavy favourites, and 79%
on fighters the market prices at -400 still loses money. Nothing here has been
measured against odds; these figures say which picks are *reliable*, not which
are *profitable*. That needs the odds data joined to the graded results.

### The experience gate does not replicate

An earlier look at the 145 graded live predictions showed 66.0% where both
fighters had 6+ prior UFC bouts. On the full held-out set with a fixed base
model that does not hold: the gate covers 27.6% of bouts at **59.8%**, against a
58.0% base. The original figure came from a smaller sample and a differently
trained model. Experience is a weak selector on its own; confidence is the
strong one.

### ROI: the picks lose money

`roi.py` settles one unit per pick against historical odds
(`data/odds.csv`, fetched by `sync_kaggle.py fetch-odds`).

**The 2026 rows of `odds.csv` are not closing lines.** Each is the best price of each side
across the books, often from two books, taken whenever a run last fetched the card. From
2026-12-22 (F1-10) a settled bout's row also carries the median book's pair (`median_a`,
`median_b`, `books_median`), when that line was seen (`seen_at`), the card's first bout as the
feed lists it (`first_bout`) and the minutes between them (`minutes_before_first`, negative when
seen after the card began). A row already written gets them only while the price cache still
holds the bout at the same best pair; older rows leave them empty. `grade.py` reports how many
were seen within 3 hours of the first bout and both pairs' margins (`near_close` in
`performance.json`).

From 2026-01-01, of 130 graded picks the 65 that could be priced:

| strategy | bets | won | ROI |
| --- | ---: | ---: | ---: |
| every pick | 65 | 56.9% | **−8.9%** |
| confidence >= 0.2 | 52 | 59.6% | −7.0% |
| confidence >= 0.4 | 38 | 60.5% | −9.2% |
| confidence >= 0.6 | 19 | 63.2% | **−13.3%** |

**Every strategy loses, and tightening confidence makes it worse.** The hit
rate rises with confidence (56.9% to 63.2%) while the return falls, because
the confident picks are shorter favourites: you win more often and are paid
less each time, and the second effect is larger. This is what "accuracy is not
edge" means in practice.

Caveats: only half the picks could be priced - the odds source covers 275 of
the ~358 bouts in the window and spells some names differently - and 19 bets at
the tightest filter is a small sample. The direction is consistent across every
tier, which is the part worth trusting.

### Pruning the weak features makes it worse

`experiments/feature_pruning.py`, choosing on 2025 and confirming once on 2026:

| feature set | n | 2025 accuracy | Brier |
| --- | ---: | ---: | ---: |
| **all 57** | 57 | **73.8%** | 0.1863 |
| drop negative-importance | 31 | 70.1% | 0.1869 |
| drop negative and near-zero | 23 | 69.7% | 0.1878 |
| top 20 | 20 | 68.3% | 0.1905 |
| top 10 | 10 | 68.3% | 0.1922 |
| top 5 | 5 | 71.6% | 0.1913 |
| winrate_diff alone | 1 | 69.1% | 0.1984 |

Every reduced set is worse. Dropping the 26 features with negative or
near-zero importance costs **3.7 points**.

This is not a contradiction of the audit. Permutation importance measures what
one feature adds *given all the others*, so a feature can score zero or
negative and still carry information the ensemble uses in combination with
something else. Scoring near zero individually is not the same as being
useless, and the 56 features around `winrate_diff` are collectively worth about
4.7 points (69.1% alone against 73.8% together).

The practical conclusion: **do not prune, and do not rewrite the weak features
one at a time.** Their individual contributions are too small for that work to
pay, and the measurement says removing them costs accuracy.

### The model does not beat the market

`edge.py` compares the model's probability against the bookmaker's own, on the
same 65 fights, with the market de-vigged first.

| | Brier | log loss |
| --- | ---: | ---: |
| model | 0.2661 | 0.7417 |
| **market (de-vigged)** | **0.2057** | **0.5993** |

The market is substantially better calibrated. And the decisive number:

**On the 24 fights where the model and the market picked different fighters,
the model's pick won 9 — 37.5%.**

If the model held information the market lacked, its disagreements should win
*more* often than the market's. They win considerably less. Those
disagreements are not edge; they are the model being wrong in a way the market
already knows about.

| segment | n | won | model said | market said | ROI |
| --- | ---: | ---: | ---: | ---: | ---: |
| backing a favourite | 44 | 70.5% | 73.6% | 68.8% | −0.4% |
| backing an underdog | 21 | 28.6% | 68.3% | 36.4% | **−26.7%** |
| heavy favourites (≤ −300) | 22 | 81.8% | 73.9% | 77.9% | +0.7% |
| long underdogs (≥ +200) | 7 | 14.3% | 61.3% | 27.6% | **−41.4%** |

The underdog rows are where it breaks. The model thinks a +200 underdog wins
61% of the time; they won 14%. Backing favourites is roughly break-even, but
that is just following the market and paying the vig.

Caveats: 65 fights, half the picks unpriced, and the source does not say
whether these are opening or closing lines. The direction is consistent across
every segment and the disagreement result points the wrong way for an edge
thesis, so the burden of proof sits with anyone claiming otherwise.

### What the 2026 drop actually was, in part

`auc_by_year` walks a model forward year by year, training on everything before
each year and scoring it:

    2015-2025   AUC 0.749-0.826, mean 0.776, std 0.023
    2026        AUC 0.646  ->  5.6 standard deviations below its own mean

Eleven years of real ranking ability then a cliff, which is a break rather than
a model that never worked. Three candidate explanations were tested and two
were ruled out.

**Not the blank window.** The dataset has a four-month hole where every
striking, takedown and control statistic is missing (2025-09-13 to 2025-12-06,
145 fights, October and November 100% blank). 56.6% of 2026 fights involve a
fighter who fought inside it, which looked decisive. It is not:

    2026, split by exposure       n   accuracy    AUC
      neither fighter           148      60.1%  0.637
      one fighter               142      63.4%  0.653
      both fighters              51      62.7%  0.660

Unexposed fights rank slightly *worse*. A placebo running the same split on
2025 against the equivalent 2024 window separates by +0.027, confirming the
method rather than the hypothesis.

**Not missing fight history.** Bucketing by the less-experienced fighter's
record, against 2024 as a reference:

    bucket                2026            2024
    debut            54.3%  0.650     82.1%  0.892
    1-2 prior        61.9%  0.664     69.6%  0.795
    3-5 prior        63.8%  0.630     72.6%  0.823
    6+ prior         67.7%  0.694     69.4%  0.817

Debutants were the model's *best* bucket in 2024 at AUC 0.892, so non-UFC
history cannot improve them. And 2026 is worse in every bucket including 6+,
where extra history adds nothing. This is what closed Path B in its original
form.

**Partly a unit mismatch, which was ours.** `schema_map` mapped
`r_reach_inches` onto `r_reach` and `r_weight_lbs` onto `r_weight` as straight
renames into columns holding metric. Height arrived as `6' 3"` into a
centimetres column and dob with a different separator:

    r_reach    before 181.88     after  71.54     (inches -> cm)
    r_weight   before  72.20     after 160.60     (lbs -> kg)

358 rows, every one this project synced. Fixed in `transform`, with `fix-units`
converting the rows already written (2,864 cells) and `sync` now refusing a
column that sits 2+ SD from existing rows. Worth **+0.019 AUC**:

    2026 before   61.9%   AUC 0.646   Brier 0.2433
    2026 after    63.0%   AUC 0.665   Brier 0.2366

That is about 15% of the gap. The rest is still open.

### The professional record is missing from every synced row

`adversarial_rows` trains a classifier to tell our rows from the original
builder's, with a same-builder pair as control:

    CONTROL  2024 vs 2025 (same builder)   AUC 0.477
    TEST     2025 vs 2026 (transform)      AUC 0.670   excess +0.193

    top distinguishing columns:
      b_losses  b_wins  r_wins  r_losses  b_draws  r_draws

Same-builder rows are interchangeable. Every column still giving 2026 away is
the professional win/loss/draw record: 69.9% of 2026 debutants have none, where
the same bucket in 2024 has none missing.

`carry_forward_records` carries each fighter's record forward from local history
and leaves a fighter it has never seen blank rather than assuming 0-0. That is
correct given its inputs - `inspect-fighter` confirms upstream's `fighter.csv`
carries only `height, dob, stance, str_acc, sapm, str_def, td_avg, td_acc,
td_def, sub_avg` and **no record column at all**.

So the record has to come from somewhere else, and this is the one place a
non-UFC source is genuinely needed - not to model debutants better, which 2024
shows was never the weakness, but because the record counts bouts outside the
UFC and 358 rows are structurally unlike the other 8,229 without it.

Candidates found by `search-mma`, not yet inspected for a record column or for
name overlap with the 2,584-fighter roster:

    binduvr/pro-mma-fighters                    273KB  2021-08-12
    cullenwatson/every-ufc-bellator-one-fc-pfl  151KB  2023-10-29
    leandroiber/mmastats                        9.2MB  2026-06-02

### The MMR formula costs more than it adds

`mmr = mu - 3*sigma`. Sweeping the constant, as AUC of the rating difference
alone:

    k       2021    2022    2023    2024    2025    2026
    0      0.558   0.593   0.574   0.621   0.587   0.603
    1.0    0.538   0.578   0.548   0.593   0.549   0.543
    2.0    0.520   0.559   0.519   0.564   0.523   0.497
    3.0    0.504   0.542   0.498   0.541   0.506   0.466

**k=0 wins in every year and k=3 loses in every year.** Sigma spans 2.54-8.49,
so the penalty swings 7.6-25.5 points against a mu spread of 14-48 and
dominates the rating. The rating the model actually consumes is below chance in
2026 (0.466) while the skill estimate underneath it is at 0.603.

This is an in-sample sweep and needs a walk-forward confirmation before the
constant changes, but monotonicity across eight independent years is not a
selection artifact.


### The features are not the constraint

Three rounds of correctness work, measured the same way each time:

    unit mismatch (reach, weight, height)   2026 AUC  0.646 -> 0.665   +0.019
    Elo-era rating constants                          0.665 -> 0.666   +0.001
    full feature rebuild                              0.666 -> 0.669   +0.003

The rebuild was not cosmetic. It fixed the fill rule on fifteen features,
where a missing percentage became 0 and told the model a debutant lands
nothing; it added levels, known flags and eight matchup interactions the
old difference-only design could not express at all; it computed the
trajectory features that had been a constant; and it corrected an ape index
that read 0.39 or 2.60 instead of 1.02 on 9.4% of fights. 63 features became
111. Nine of eleven historical years improved and 2024 accuracy rose from
72.1% to 75.8%.

The headline is still +0.002 on the historical mean.

    2015-2025 mean AUC   0.777 -> 0.779
    2026 AUC             0.666 -> 0.669

2026 remains about 0.11 below its own history, and that gap has now survived
adjustment layers, recalibration, the blank data window, missing fight
history, unit errors, rating constants, and the whole feature layer. Every
one of those was a real defect and fixing it was right. None of them was the
reason.

What that leaves is information rather than encoding. On the same 2026
fights the market scores AUC 0.741 against the model's 0.669, and it is
better in 98% of bootstrap resamples. The market prices things this dataset
does not contain: camp changes, injuries, weight-cut trouble, late
replacements. No amount of rearranging the columns we have will recover
what was never recorded.

### Our features against the closing line (D1-08): nothing measurable

`experiments/market_offset_test.py`, registered first, asked the bigger question once: a
model that starts FROM the de-vigged close (XGBoost with the close as its starting point) and
learns only a correction from all our winner features, walked forward by year from 2018 on the
3,252 priced decision-set fights. Against the market alone: -0.00155 [-0.00446, +0.00140] -
FAIL, nothing measurable (the point estimate leans to a small gain, and the test was at the edge
of its power, so a gain under about 0.004 is not ruled out). Against the shipped blend it is
better, -0.00379 [-0.00696, -0.00055]: starting from the close beats blending with it.

The rule that follows: **a new winner-feature idea first passes a check against the market's
misses (`experiments/residual_harness.py`: does the feature explain what the close got wrong?)
before it gets a `model_compare` arm.**

### "Robbed" and "lucky" decisions and the next price (D1-15): no effect

A decision is flagged when the round statistics (knockdowns, then significant strikes, then
control time) favoured the loser; the loser's next fight is marked robbed, the winner's lucky.
`experiments/stat_robbed_test.py`, registered first, asked whether the next price is too long on
robbed fighters and too short on lucky ones: 862 marked next fights from 2015, the signed residual
against the market alone -0.006 [-0.042, +0.029] - FAIL. Robbed fighters alone did, if anything,
a little worse than their next price. The market reads the fight, not just the result; no feature
test follows.

### Six candidate feature groups: none ships

Six new feature groups were built and tested once against the shipped
126-feature model, in tests registered before they ran
(`experiments/candidate_features.py`; A5 and A6 each in a test of their own,
`experiments/candidate_debut_test.py` and `experiments/candidate_home_test.py`).
The data were 2,088 held-out fights from 2023 to 2026, walked forward by
year, and 1,005 of them had a price. The rule:

- a group ships only if its model-only log-loss change has an upper bound
  below zero;
- and, in the 0.75 market blend, its change is at most zero with an upper
  bound of at most +0.002.

Intervals are the wider of the event and fighter bootstraps (4,000 draws)
at the 1 - 0.05/7 level. A negative change is better.

    group                              model-only change            blend change
    A1 opponent-adjusted stats         +0.0007 [-0.0012, +0.0027]   -0.0000 [-0.0007, +0.0007]
    A2 recent damage                   +0.0008 [-0.0018, +0.0033]   +0.0001 [-0.0007, +0.0009]
    A3 activity (UFC bouts only)       +0.0005 [-0.0013, +0.0022]   +0.0001 [-0.0006, +0.0007]
    A4 five-round cardio               +0.0012 [-0.0006, +0.0032]   +0.0001 [-0.0006, +0.0008]
    A1-A4 together                     +0.0003 [-0.0025, +0.0032]   -0.0000 [-0.0010, +0.0010]
    A5 pro record before the UFC       -0.0016 [-0.0066, +0.0036]   -0.0003 [-0.0021, +0.0015]
    A6 home country and travel         -0.0067 [-0.0151, +0.0011]   -0.0042 [-0.0066, -0.0020]

Every group fails the first condition, so nothing ships.

A5's point estimate is better than the baseline, but its interval runs
from clearly better to clearly worse. It was built for
debutants, yet on the 425 debutant fights its point estimate is worse.

A6 came closest (`experiments/candidate_home_test.py`). It was blocked at
first: `fighter_profile.py` read the infobox key `fightingoutof` where the
field is `fighting_out_of`, so only 9 of 2,664 profiles held a home base.
After the fix and a re-read, 2,345 do, and both corners' home is known on
61% of fights since 2015.

- Its model-only interval ends just above zero, so it fails.
- In the blend, its interval lies wholly below zero.
- Even a pass would not have shipped it. The home base is the article as
  read on 2026-12-20, not as it stood at each fight.

By year, the gain is largest in 2023-2024 and reverses in 2026, the year
nearest the read date. That fits a home base that records where a
fighter's career took them afterwards better than it fits home advantage.
Only a test on fights after the read date can tell the two apart.

This is the same finding as the section above, reached from the other side.
Columns rebuilt from the data we already have (A1-A5) do not move the model.
The one group with a hint of signal, A6, uses new data, and that data is not
point in time.


### The KO/submission split comes from the method estimator (D1-12)

Under the finish bar the app says how a finish would arrive. That split was the model's three-way
method chances, never measured. `experiments/finish_split_test.py`, registered before it ran,
scored it against `method_price`'s (the estimator taught on the books' six-way method prices,
refitted each year on earlier books only) on the 858 finished 2021-2024 fights with a closing
moneyline. Log loss of P(KO | finished): the estimator 0.617, the model 0.650, a constant split
0.650 - the model's split was no better than always saying the usual KO share. The difference,
-0.034, has an interval of -0.049 to -0.018: **PASS**. So the card's `finish_split` is the
estimator's whenever the bout's method legs were estimated, and the model's own (labelled so,
with the reason) when they were not.

### Hand-typed guesses: the style table goes, the age windows stay (D1-16)

Two kinds of winner feature rested on typed numbers, not fitted ones: `archetype_matchup` and
`archetype_clash` (a 5 x 5 style table) and `prime_wc_diff` (peak-age windows per weight class).
`experiments/hand_typed_test.py`, registered before it ran, removed each from the shipped recipe
on the 4,510 decision-set fights (3,252 priced) and asked whether the log-loss interval stayed at
or under +0.002, alone and in the blend. The style table: model +0.0006 [-0.0006, +0.0017], blend
+0.0001 [-0.0002, +0.0004] - no harm, so it left the winner model (the method models keep it,
unmeasured there). The age windows: model +0.0012 [-0.0006, +0.0030], too wide to show no harm,
and in the blend +0.0005 [+0.00002, +0.0010] - a small cost - so `prime_wc_diff` stays.

The +-2% cage-size and altitude adjustments, which nothing could ever measure, were deleted
outright. Five live cards from 2026-06-20 to 2026-11-07 had set `cage_size: 'small'` on every bout
(the commit lists them); a context that still names either key is now warned about and ignored.

### The round chart is built from the finish bar (D1-11)

The round-by-round chart came from the simulator, which finishes more fights than happen, so it
and the finish bar disagreed about the same thing. Now P(distance) is 1 - the finish bar, and the
finish chance is split across rounds by a small model per scheduled length (`round_chart.py`).
`experiments/round_chart_test.py`, registered first, replayed it walk-forward on 5,427 bouts from
2016 against pooled round shares (the simulator cannot be replayed point in time): ranked
probability score 0.2190 against 0.2291, interval -0.0131 to -0.0071, better every year - PASS.
Two secondary readings matter: on the 4,294 bouts the simulator could run, its chart (flattered
by whole-archive constants) scored about the same (difference +0.0014, interval -0.0008 to
+0.0037), so the gain is agreement, not accuracy over the simulator; and the replayed finish bar
scored worse than a constant on finish-or-distance log loss (0.718 against 0.695), with the right
average but confident misses. The live grade of `p_finish` (D1-13) will say whether the live bar
does the same. The simulation caveat now reads its finish share from that result.

### A rating weighted by how each fight was won (D1-14) - failed, not shipped

`method_rating.py` replays the TrueSkill ratings with each update scaled by the kind of win (a
split decision moves the ratings least, a first-round finish most), its five weights fitted on
2011-2017 only. `experiments/method_rating_test.py`, registered first, put it in the model in
place of the plain replay on the 4,510 decision fights from 2018: model alone +0.00059
[-0.00166, +0.00279], blend +0.00038 [-0.00024, +0.00102] - FAIL, no gain. The weighted rating
is a better rating on its own (win log loss 0.680 against 0.697), but the model already reads
how fights were won through its other features. Nothing changed.

## Known issues

- **`TRUESKILL_BETA = 4.17` contradicts the data** (β ≈ 5.0, above). It feeds
  `bayesian_win_prob`, so that feature is computed on the wrong scale.
- **`opp_quality` mixes two scales.** Real values run −2.6 to 31.4, but a
  debutant gets the constant `1500` (`calc_opponent_quality`). That fires on
  **18.8% of fights**, making `opp_quality_diff` effectively a debut flag
  multiplied by ~1486: its overall std is 628.8, versus 6.30 among fights where
  both fighters have history.
- **`base_prob` is nearly constant.** `MMR_SCALE = 120.0` was tuned for an
  Elo-like scale. With actual `mmr_diff` spanning −25…+31, `base_prob` only
  spans 0.448–0.565 (std 0.015), so a documented headline feature carries
  almost no signal.
- **No professional record on synced rows.** 69.9% of 2026 debutants have no
  win/loss/draw record, and `adversarial_rows` makes it the dominant structural
  difference between our rows and the original builder's. Upstream carries no
  record column, so it needs another source (above).
- **`mmr = mu - 3*sigma` is worse than `mu` alone** in every year measured
  (above). The constant has not been changed yet, pending a walk-forward test.
- **One bout is still missing its statistics**, `2025-10-04 Ateba Gautier vs
  Tre'ston Vines`, which `repair` could not match upstream. It refuses rather
  than guessing.
- `predict_fight_prod()` is called three times per fight per run (card table,
  compact summary, bettability analysis). Worth caching before this sits behind
  an API.

## What refits automatically, and what never does

Library versions are pinned exactly in `engine/requirements.txt` (G1-15), so a library release cannot change a fit by itself; a version bump is its own pull request.

- **Refitted on every predict run** (`predict_card.py`, on the dataset as it is that day): the winner
  ensemble (logistic regression, random forest, XGBoost, MLP), its Platt calibration, and the method, finish
  and round heads, on the temporal train / calibration / test split described under Model.
- **Never refitted automatically:** the hyperparameters (`RUN_OPTUNA = False`: the pre-tuned values in the
  file), the feature list, the market blend's weight and the method price estimator
  (`engine/data/method_price.json`, frozen). Each changes only through a registered test and a pull request.
