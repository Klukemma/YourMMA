# YourMulti: same-day parlays

https://klukemma.github.io/YourMMA/parlays/app/ - the fourth page beside the UFC, NFL and soccer desks.

One ticket a day, every leg played that day (the US Eastern calendar day of each start):
among the day's 12 likeliest picks from the three apps - each at least a 50% chance and
priced - the combination of 1 to 6 legs paying 3-5x with the highest chance that every leg
lands. The rule is in `engine/sameday.py`'s docstring and was fixed before it was measured.

**Measured** (`engine/experiments/sameday_backtest.py` -> `data/sameday_backtest.json`): every
day from 2016-08-01 to 2026-08-08, point in time, at the prices on file, beside a market-only
control. 1,245 tickets, 420 won (33.7% against the picks' 31.8%), +4.5% a ticket
(-3.7% to +12.6%); last 3 years +5.1% (-9.9% to +19.8%); the control -0.8%. The typical ticket
pays about 3x with two or three legs. No established edge: the market is hard to beat.

**The underdog ticket** (v1, fixed in `engine/sameday.py` before any of its results): a second
ticket a day, for variety and a bigger payout - never the better bet. Each event's market
underdog (the side the no-vig price rates under 50%; in soccer the less likely team, never the
draw) priced 2.00-4.00 is a candidate; a seeded lottery draws one, in proportion to its chance
(close to an even draw), and the likeliest picks from the day's other events fill it to 3-5x -
almost always one favourite, so a ticket is a dog plus one leg at about 3.8x.

**Measured** the same way on the same days (`data/sameday_backtest.json`, under `dog`): at the
live draw (the lottery with its seed, the salt `sameday-dog-v1`) 1,487 tickets, 397 won (26.7%
against the prices' 24.4%), -1.6% a ticket (-9.9% to +7.0%); over the 1,000 simulation draws
-9.9% (-14.7% to -4.7%); by the prices -8.5%. The live draw drew well: it ranks above 992 of the
1,000, and one draw's luck is not the rule's. Beside the likeliest ticket, on the 1,132 days both
exist, it won 6.1 points less often; holding both returned +4.0% a unit at the live draw, -1.9%
over the draws (-6.7% to +3.2%) and -10.2% by the prices. No edge: a dog leg carries the heavier
margin, and the market is hard to beat.

Both records leave out the UFC fights that ended without a winner (92 of 5,050 in the window):
the UFC history keeps decided fights only, so they are never legs there, while live such a leg
voids. The json's caveats count them, with every other caveat; the figures in this README are
that file's, and `engine/tests/test_dog_measure.py` holds them to it.

<!-- v2 figures: written by engine/experiments/sameday_backtest.py --v2 from data/sameday_backtest.json (key "v2"); a re-run rewrites them - do not edit by hand -->
**Tickets v2** (fixed in `engine/sameday.py`'s docstring, "TICKETS v2", on 2026-11-14 before any of their results; asked for to make the builder more active and more diverse): four tickets a day, each 3-5x and logged and graded on its own, from a wider pool - soccer's shipped pick from every league in the app, over/under 2.5 goals where a league ships it from the market, NFL spreads and totals, and UFC method props (a corner wins by KO/TKO, by submission or by decision). LIKELIEST v2 is v1's rule over the wider winner pool; UNDERDOG v2 is v1's underdog lottery with its own salt (`sameday-dog-v2`); MIXED is the likeliest combination that holds at least one leg other than a winner pick; PROPS (UFC card days only) is one method prop drawn by a lottery (`sameday-props-v1`) plus the likeliest fill. Live no odds feed prices a prop, so a prop leg carries the METHOD ESTIMATOR's price (`engine/method_price.py`), marked as an estimate, and a ticket holding one shows its multiplier as an estimate.

**Measured** (`data/sameday_backtest.json`, under `v2`) every day from 2016-08-01 to 2026-08-08, point in time: the four kinds that ship made 8,586 tickets (2.35 a day, a ticket on 84.4% of days) against v1's 2,732 (0.75 a day). LIKELIEST v2 2,690 tickets, 833 won, -4.4% a ticket (-9.7% to +1.1%), by the prices -15.3%; MIXED 2,616, -9.6% (-14.9% to -4.3%), by the prices -14.6%; UNDERDOG v2 2,969 at the live draw, -8.1%; over the 1,000 simulation draws -7.4% (-10.6% to -4.3%), by the prices -11.6%. Props history ends 2024-12-07, so PROPS is measured 2016-08-01 to 2024-12-07, "as live" - drawn and chosen by the estimator's chance and price in the live band, as live does, and paid at the real prop: PROPS as live (the headline) 311 tickets, 75 won, -13.6% a ticket (-30.8% to +3.7%); over the 1,000 simulation draws -8.9%; by the prices -23.6%; on the same days as priced (chosen and paid at the real props) -10.4%, by the prices -23.2%, and as live weighted by the real book's split (an input live never has) -11.8%; as priced on every one of the 329 days with props (the cards without an estimate included) -7.6%, by the prices -23.2%. The live draws are one draw each: UNDERDOG v2's drew about average (above 404 of 1,000 simulation draws), PROPS as live's drew about average (above 294 of 1,000).

None of the four kinds' 95% intervals lies above zero; UNDERDOG v2 and MIXED's lies wholly below it. No v2 ticket is an edge: every leg pays the bookmaker's margin - a prop's book a median 22.6% across its six outcomes against 4.0% for the same fights' moneyline pair - and the market is hard to beat. The json's 17 v2 caveats say what these records leave out or cannot know (the extra leagues and the NFL lines priced at the close, the estimate's error, the end of the props history and the cards without an estimate, the over/under league set chosen by a rule that read results, the prior exposure, among others); every one stays, the page shows them, and the figures here are that file's - `engine/tests/test_v2_measure.py` holds them to it.
<!-- end of the v2 figures -->

**The margin's reading (C1-18).** Every "by the prices" figure here removes the bookmaker's margin
proportionally. `engine/devig.py` holds four readings (proportional, additive, power, Shin), and a
pre-registered test (`engine/experiments/devig_test.py`, run once, result in `devig_test.json`) scored them
on every priced event in the leg files. No method read the outcomes best in both the first years and the
last three, so the proportional reading stays and no other column is shown; the test's notes give the
numbers, among them that proportional reads favourites a little low.

**LIKELIEST v3 (C1-17), not shipped.** A version that takes, from the same pool and band, the ticket paying
the least margin and skips the costliest fifth of days was fixed in `engine/sameday.py` and tested once
(`engine/experiments/sameday_v3_test.py`, result in `sameday_v3_test.json`). It paid less margin in both
periods, but in the last three years it left fewer days with a ticket than the bar fixed before the run,
so it failed and nothing live builds it; the test's notes give the numbers.

**No price cap on the underdog (C1-16).** Whether longer underdogs lose more within UFC or the NFL was tested once
(`engine/experiments/dog_price_test.py`, result in `dog_price_test.json`): neither sport's slope cleared zero in both
periods, so the underdog ticket keeps its 2.00-4.00 band and no underdog v3 is built; the test's notes give the numbers.

**Live** (`engine/build_sameday.py`, run by `.github/workflows/parlays.yml` after any sport's
runner and on a schedule): reads `app/data/card.json`, `nfl/app/data/week.json` and
`soccer/app/data/matches.json`; never uses a leg whose start has passed; rebuilds a day's
ticket at the latest prices until its first leg starts, then locks it; logs every ticket to
`data/history.json` and grades it from each sport's own results.

Rebuild the history and the backtest (offline, about three minutes):

    python parlays/engine/legs_history.py
    python parlays/engine/experiments/sameday_backtest.py

Tickets v2 have their own files and their own run, which leave every v1 file and number as it was:

    python parlays/engine/legs_history.py --v2
    python parlays/engine/experiments/sameday_backtest.py --v2

The first writes `data/legs_v2_*.csv.gz` and `data/legs_dogs_v2_soccer.csv.gz` (with
`data/legs_v2_ufc_method_left_out.csv.gz`, the fights whose props are left out and why); the second
puts the measurement under the json's `v2` key, writes `data/sameday_v2_tickets.csv.gz` and rewrites
the v2 paragraphs above from the json. It checks that its 1,000-salt draws reproduce
`sameday.build_underdog_v2` and `sameday.build_props` at the live salts, and stops if they do not.

`legs_history.py` builds each sport in its own process (the UFC and soccer engines both have a
package named `experiments`) and writes the pick side (`data/legs_*.csv.gz`) and every event's
market underdog (`data/legs_dogs_*.csv.gz`). The soccer legs come from this checkout's
`soccer/engine` - the shipped pick the live legs take; `--soccer-engine DIR` builds them from
another one (main's, to compare). The backtest checks that its 1,000-salt draw reproduces
`sameday.build_dog` at the live salt, and stops if it does not.

For entertainment and analysis - not betting advice.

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

## What refits automatically, and what never does

Library versions are pinned exactly in `engine/requirements.txt` (G1-15), so a library release cannot change a fit by itself; a version bump is its own pull request.

Nothing is fitted here. Each run reads the three sports' app files as they are and builds the tickets by
the rules in `engine/sameday.py` (the band, the leg limit, the salts and the price rules), which are fixed in
code and change only through a registered test and a pull request.
