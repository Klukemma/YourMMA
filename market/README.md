# Butterfly: market research engine

An event-to-effect research engine for stocks. It gathers prices, macro data, FX,
company filings and world news. It maps what depends on what, traces the ripple an
event sends through that map, and **writes every prediction down before its outcome
exists** so it can be graded honestly afterwards.

Research comes first and trading later. Nothing here places an order. Real money
waits until the ledger shows an edge after costs (see *Gates*).

> Development home. This folder lives in a public repository: never put keys or
> account details here. `market/.env` is gitignored.

## Quick start

```bash
cd market
pip install -r requirements.txt
python -m pytest tests -q

python -m butterfly fetch all              # prices, macro, fx, news, filings
python -m butterfly backtest --cash DTB3   # trend switch vs buy-and-hold, 1% spread charged
python -m butterfly ripple event:opec_cut --tickers-only
python -m butterfly predict --ticker XOM --direction 1 --horizon 21 --confidence 0.6 \
    --event "OPEC+ cut announced" --chain "cut tightens supply" "oil rises" "XOM upstream revenue rises"
python -m butterfly verify                 # the ledger was never edited
python -m butterfly grade                  # score every closed prediction
```

## What's in it

| Module | Job |
|---|---|
| `sources/prices.py` | Daily prices: Tiingo (free key, decades) if set, else the xStock's own Kraken candles (since it listed, mid-2025) |
| `sources/kraken.py` | Kraken public data: xStock pairs, live bid/ask census, daily candles, full trade history |
| `sources/macro.py` | FRED: yields, T-bills, oil, gas, dollar, VIX, credit spreads, breakevens. ECB FX rates via Frankfurter |
| `sources/sec.py` | EDGAR: each company's 10-K / 10-Q / 8-K with exact acceptance times; filing text; Risk Factors and Business sections |
| `sources/news.py` | GDELT world news for standing themes (shipping, energy, rates, trade, chips, weather, FX), de-duplicated and time-stamped |
| `graph.py` | The dependency map, plus `ripple()`: signs and weights multiplied along every path from an event |
| `ledger.py` | Append-only, hash-chained prediction log |
| `grader.py` | Scores predictions against the benchmark, with baselines and calibration |
| `backtest.py` | Monthly trend switch vs buy-and-hold, with the spread charged on every trade |

## The rules that keep it honest

1. **No backdating.** The ledger stamps `created_at` itself, and a caller can't
   supply one. Each record carries the hash of the one before it, so editing or
   deleting an old call is detected (`verify`). Git history adds an outside
   timestamp.
2. **No evidence from the future.** Evidence fetched after the prediction is refused.
3. **No same-day entry.** A prediction enters at the close of the first trading
   day *after* the day it was made (New York time).
4. **Accuracy isn't edge.** A call is graded on return relative to SPY, and the
   whole set must beat two free baselines on the same windows: *always long* and
   *21-day momentum*. Long calls are also scored as real xStocks trades, net of
   the cost each way (`SPREAD_PER_SIDE`, 0.15%: Kraken Pro taker fee 0.10%
   plus spread; see *Costs*). The MMA engine taught this lesson: 57–63% hit
   rates that still lost money.
5. **AI models know the past.** Any model reasoning about old news already knows
   what happened next, so historical "tests" of the reasoning are contaminated.
   The ledger only counts predictions made live, going forward.
6. **Every map edge names its source.** The seed map (`data/graph.json`) comes
   from general knowledge, and every edge is `verified: false`. An edge becomes
   verified once it is confirmed against a filing, and its `source` then becomes
   that filing's URL. `ripple --verified-only` uses confirmed links only.

## Prediction markets (Polymarket)

The idea: Polymarket odds on real-world events (Fed moves, tariffs, elections,
wars) as an input. **The catch** (the point of the Spain-election example): a
90%-likely outcome is already ~90% in stock prices *before* it happens. Prices
move on *changes* in probability and on the surprise at resolution, not on
the level. So this was planned in three rounds of critique, and the result is
a staged plan, each stage with a pre-set kill rule:

1. **Study C - is Polymarket itself mispriced?** (built, runnable now). Do
   favorites priced 0.80-0.97 pay more than they cost after the spread and the
   interest the locked stake could have earned? Spec frozen in
   `butterfly/studies/spec.py` before any outcome data was pulled. One
   observation per event, calendar as-of dates (never "N days before it
   resolved", which leaks the outcome), discovery up to 2025-06-30 and
   confirmation after, week-clustered bootstrap. Report:
   `data/reports/polymarket_calibration.md`.
   **Result (2026-12-02): FAIL.** 2,921 events. Favorites do win slightly
   more often than their price says (+1.7c per share), but after carry that
   is +1.36c, below the ~2c half-spread actually quoted today. It is
   +1.2c in 2023 to mid-2025 and -0.4c after, and the confidence interval
   includes zero both times. Expected on $200: about -$16/yr at today's
   spreads, before Polymarket's new taker fees. Not a strategy.
2. **Study A - do xStocks keep moving after a probability jump?** Spec frozen
   in `butterfly/studies/spec_a.py` (critiqued once before freezing). Fed-cut
   and US-Iran escalation markets drive SPYx / QQQx / GLDx. Entry and exit
   use real Kraken trade prices an hour after the odds are known. The bar is
   beating the 0.3% round trip *and* simply holding on the same days. Report:
   `data/reports/study_a_lag.md`.
   **Result (2026-12-20): INCONCLUSIVE.** Only 12 signal days had a real
   tradeable price, because xStocks hardly traded overnight before ~Sept
   2026. Those 12 days: -0.36% (discovery) and +0.55% (confirmation) a
   trade, and neither is distinguishable from zero. A forward holdout
   (same rules, from 2026-12-21) needs about a year of days. Re-run then.
3. **Study B - risk filter.** Delay new purchases before scheduled
   high-variance events. Deferred until A has data.

```bash
python -m butterfly fetch polymarket            # closed events + history, open-market spreads
python -m butterfly study calibration           # Study C report
python -m butterfly fetch studya                # Fed/Iran markets + Kraken trades
python -m butterfly study lag                   # Study A report
```

`POLY_SAMPLE_PCT` (deterministic share of events), `POLY_MAX_MINUTES` and
`POLY_RPS` bound a run. Closed-market history never changes, so reruns only
fetch what is new. `.github/workflows/polymarket.yml` runs the same thing on
GitHub Actions (manual trigger, once the file is on the default branch).

## Costs

How you buy matters more than anything this engine predicts:

| Route | Per buy or sell | Round trip |
|---|---|---|
| Kraken **Pro** order book (taker) | 0.10% fee + ~0.02% half-spread (median full spread 0.03%, Dec 2026) | ~0.25-0.3% |
| Kraken Pro, limit order that rests on the book (maker) | -0.02% (a rebate) + waiting risk | ~0% |
| Kraken app **Buy** button / convert | ~1% spread built into the price | ~2% |

The engine assumes 0.15% per side. `python -m butterfly fetch kraken` appends
a live spread census to `data/kraken/spreads.csv` on every run.

## Gates

| Stage | Pass to move on |
|---|---|
| Backtest | Trend switch beats buy-and-hold after the spread in most 5-year blocks and most windows (6–12 months), not one lucky setting. Otherwise: buy and hold |
| Ledger | 150+ graded live predictions; mean signed abnormal return beats both baselines; long calls positive after the round trip; confidence calibrated |
| Paper | 2–3 months of a pretend $200 account tracking the backtest / ledger |
| Live | Real money only after all of the above |

## Where it runs

| Source | Dev container | GitHub Actions | Needs |
|---|---|---|---|
| FRED macro, ECB FX | yes | yes | nothing |
| Kraken xStock prices, spreads, trades | yes | yes | nothing |
| Tiingo prices (optional, long history) | no | yes, with the secret | `TIINGO_API_KEY` (free account) |
| SEC EDGAR | yes | yes | `SEC_USER_AGENT` = your name and a contact email |
| GDELT news | no (refused) | yes | nothing |
| Polymarket (Gamma, data-api) | yes | yes | nothing |

`.github/workflows/market.yml` runs the whole loop on GitHub Actions on every push
to the dev branch (and, once merged to the default branch, every weekday after
the US close), then commits the data back. Put both keys in `market/.env`
locally and as repository secrets for Actions.

## Next steps

- Verify the seed edges against 10-K Risk Factors / Business sections, and grow
  the map from filings: suppliers, customers, geographic revenue, commodity and
  FX exposure.
- Daily reasoning pass: new 8-Ks + news clusters -> events -> ripple -> AI
  reasoning -> ledger entries, run as scheduled sessions.
- Paper portfolio from ledger calls above a confidence threshold.
