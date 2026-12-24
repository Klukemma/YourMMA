# The app

A static page. It reads JSON the engine writes into `app/data/` and runs
entirely in the browser, which is what lets it work from a phone with nothing
deployed but files.

    app/
      index.html     the page
      app.js         rendering, tab by tab
      matchup.js     a checked port of engine/matchup.py
      manifest.json  what a phone reads before offering to install it
      sw.js          the service worker: offline, and the install prompt
      icons/*.png    drawn by scripts/make_icons.py
      data/*.json    written by the engine, never edited by hand

## Where the data comes from

| file | written by | holds |
|---|---|---|
| `card.json` | `engine/predict_card.py` | the current card: model pick, odds, simulation, parlays |
| `fighters.json` | `engine/build_app_data.py` | every fighter's career state, columnar |
| `names.json` | `engine/build_app_data.py` | id to display name, for the search box |
| `performance.json` | `engine/build_app_data.py` | track record, the three strategies, AUC and ROI by year |
| `constants.json` | `engine/build_app_data.py` | the league baselines and weights `matchup.js` needs |
| `cards/<date>-<event>.json`, `cards/index.json` | `engine/card_archive.py` (called by `predict_card.py`) | each earlier card's full `card.json` as it stood before the first bout, drawn by the Card tab's **Past cards** with the same bout card and each pick's result from `performance.json` |

`build_app_data.py` runs in seconds and needs only the dataset. `card.json` is
written at the end of a full `predict_card.py` run, because it needs the
trained model.

    python3 engine/build_app_data.py

CI refreshes the first four on every sync. The past cards were backfilled from
git history once (`python3 engine/card_archive.py --backfill`); after that,
`predict_card.py` archives the card on file before another event replaces it.
An opened bout opens every section at once, with one switch to fold them all,
remembered per phone.

## Why matchup.js is not trusted

The Compare tab computes advantages in the browser so any two fighters can be
matched without a server. That means one formula exists in two languages, and
two implementations diverge the moment either is edited - silently, because a
browser shows a slightly wrong number with no complaint.

So `engine/tests/test_app_js.py` executes `matchup.js` under node against
advantages computed in Python, on real fighters including thin records, and
fails at the ninth decimal place. It also checks that every constant the
JavaScript reads is one the engine actually exports: a constant nobody writes
is `undefined` in JavaScript, which turns the arithmetic into `NaN` without an
error.

Nothing in `matchup.js` hardcodes a league baseline. They all come from
`constants.json`, written straight off `matchup.py`, so a recalibration cannot
leave the app computing against last year's numbers.

## What the app will not do

- It will not show a probability the engine did not produce. A missing number
  renders as a dash, never as zero and never as 50%.
- It will not simulate a fighter it cannot measure. More than half a fighter's
  rates assumed means no simulation, because a confident 50/50 between two
  league-average fighters wearing real names is worse than saying nothing.
- Every screen carries what its numbers are worth out of sample, read from
  the measurement rather than typed: the card's return figure and the Record
  tab's strategy table both come from `engine/experiments/strategies.json`,
  each with its range, and no strategy's range excludes zero.

## One design, three apps

YourMMA, YourNFL and YourSoccer (`soccer/app/`, see `soccer/README.md`) share one
stylesheet and one piece of app chrome (install, the menu, theme, the update
notice, the icons, the match-card pieces): `shared/desk.css` and
`shared/desk.js`. Each app carries a copy inlined between marker comments, so
each stays one page and one script for its service worker and its offline
file. Edit the shared files and copy them in:

    python3 scripts/sync_desk.py          # write every app's copy
    python3 scripts/sync_desk.py --check  # what the tests run

`engine/tests/test_desk_ui.py` fails if any copy drifts from its source, and
checks that the MMA | NFL | Soccer switch links each app to the other two.

The install offer is part of the page now: an Install banner and a menu entry
on both apps. Android's own prompt is used where the browser offers one; on an
iPhone the button shows the three Safari steps, and inside another app's
browser it says to open the page in the real browser first.

## Serving it

Any static host. Locally:

    python3 -m http.server 8000
    # then open http://localhost:8000/app/

On GitHub Pages, enable Pages for the repository (Settings -> Pages, deploy
from a branch, root) and the app is at `/app/`.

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

## Installing it on a phone

Open the hosted page and the browser offers to install it: Chrome shows
"Install app" in the ⋮ menu, Safari has "Add to Home Screen" under Share. It
then opens without browser chrome and works with no signal.

A browser only makes that offer when a short list of things is all true at
once, and the failure is silent - the button just does not appear, with no
console error saying why. So the list is asserted in
`engine/tests/test_installable.py`:

- a linked manifest that parses, with a name, a `start_url` and
  `display: standalone`
- a PNG icon of at least 192px and one of at least 512px, each really the
  size the manifest claims
- a maskable icon, or Android crops the square one and clips the mark
- a registered service worker **with a fetch handler** - without the handler
  the prompt never appears, however complete the manifest is
- HTTPS, which Pages gives you

iOS reads none of the manifest. It reads `apple-touch-icon` and the
`apple-mobile-web-app-*` meta tags, so those are checked too.

The icons are drawn without an image library, because adding Pillow to this
project to draw four circles would be a poor trade:

    python3 scripts/make_icons.py

They are committed, since a build step that needs Python is a build step the
phone cannot run.

`sw.js` caches the shell stale-while-revalidate, so the app opens instantly
and offline, but fetches `data/*.json` network-first: the card and the record
change whenever the workflow runs, and showing yesterday's card as though it
were today's is exactly the sort of quiet lie the rest of this project is
built to avoid. Offline it falls back to the cached copy, and the stamp in the
header says how old it is.

## The standalone build

`app/yourmma.html` is the whole app in one file - page, code and data - with
nothing to fetch. That shape exists because a phone opening a `file://` page is
not allowed to fetch its neighbouring files and cannot import an ES module
either, so the served build simply cannot work offline.

    python3 engine/build_standalone.py

Save the file to a phone and open it. It works in aeroplane mode. The fonts are
still linked, so online they load and offline the page falls back to the system
stack it already declares.

It is built by transforming the served files rather than duplicating them: the
module syntax is stripped and the JSON injected as `window.__YOURMMA_DATA__`,
which `load()` already prefers over `fetch`. A change to the app reaches both
builds or neither, and the builder refuses rather than guessing if either file
stops looking the way it expects.

It also drops the manifest and icon links, which a `file://` page cannot
resolve - a broken manifest link is worse than none, because it is what the
browser reads before deciding whether to offer Add to Home Screen. The meta
tags stay, since they are self-contained and iOS reads them.

Rebuild it whenever the data moves - it is a snapshot, and the footer says when
it was taken.

## Quick view (the owner's)

On the Card tab, UFC and PFL together: **All · Today · Tomorrow · 7 days** and **High confidence**
(`DESK.quickBar`, shared by the three apps). The engine's bet labels are not measured, so high
confidence is a chance: the pick at `app_export.HIGH_CONFIDENCE` or more, with its own record in
`performance.json` (`track_record.high_confidence`: the engine shown now's graded picks at that level,
one per bout, flagged when under 100). The bouts sort by the pick's price on file, the biggest payout
first; PFL bouts have no prices and go last.

**Upsets** (the owner's: "high paying underdogs with a decent chance to pull an upset"): beside High
confidence, the underdogs the market pays +150 or more on (decimal 2.5, the best price on file) that
our shown chance gives 30% or more - never the draw - the biggest payout first, with ours, the
market's and (NFL) the model alone's chance side by side. `DESK.isUpset`/`upsetRule` hold the bar;
the app's `upset_record` (a registered test of how such underdogs have done) overrides it and its
sentence shows under the list; until it is on file the list says it is not measured yet. The note
says most still lose and the market is hard to beat.

The past record (`performance.json` `track_record.upset_record`, from `app_export.upset_record`):
the pre-registered `engine/experiments/upset_record_test.py` replayed the filter over UFC fights of
2011-2024, before the app logged anything, with the shipped blend's chance and the **closing**
moneyline on file (the live filter sees pre-match prices). It carries the picks, how many won, our
mean chance and the market's beside the share that won, and the flat 1-unit return with its
bootstrap 95% interval, and one sentence built from those numbers by `shared/upset_record.py`
(never typed in the app), ending "The market is hard to beat." It is descriptive: it ships whatever
it says. Until the result is on file every number is null with a `reason`.
