# Study A: do xStocks keep moving after a Polymarket odds jump?

Generated 2026-12-20T11:18:57+00:00. Spec v2 (pre-registered in `studies/spec_a.py`).

**Question:** when Polymarket odds on a Fed cut or on US-Iran escalation jump, does the related xStock (SPYx, QQQx, GLDx) keep moving the expected way over the next day, after a 0.30% round trip (Kraken Pro)?

## Verdict: **INCONCLUSIVE**

| period | signal days | two-week clusters | mean net per trade | 90% CI (clustered) |
|---|---:|---:|---:|---|
| discovery (to 2026-03-31) | 3 | 3 | -0.36% | -1.20% to +0.49% |
| confirmation (after) | 9 | 8 | +0.55% | -0.34% to +1.72% |

- no: discovery mean net > 0
- no: confirmation lower95 > 0
- no: confirmation lower90 of excess vs always-long > 0
- yes: confirmation mean > 0 without best cluster
- not enough confirmation data (need 30 days and 12 clusters)

## Forward holdout (signal days from 2026-12-21): **INCONCLUSIVE**

Same rules, on days that did not exist when the result above was seen.

| period | signal days | clusters | mean net | 90% CI |
|---|---:|---:|---:|---|
| forward | 0 | | | |

Needs 30 signal days in 12+ two-week blocks. With ~8% of days triggering that is roughly a year: re-run `fetch studya` and `study lag` then.

## Baselines on the same days (confirmation unless noted)

| strategy | days | clusters | mean net | 90% CI |
|---|---:|---:|---:|---|
| signal (above) | 9 | 8 | +0.55% | -0.34% to +1.72% |
| always long | 9 | 8 | +0.24% | -0.78% to +1.31% |
| momentum | 9 | 8 | -1.13% | -2.25% to -0.23% |
| flipped | 9 | 8 | -1.15% | -2.32% to -0.26% |
| placebo lag2 | 8 | 6 | -0.30% | -1.12% to +0.35% |
| learned signs | 9 | 8 | -0.00% | -0.91% to +0.93% |

Signal minus always-long, confirmation: mean +0.31%, 90% lower bound -0.53%. Without the best cluster: mean net +0.06%.
Signs learned from discovery: {"SPY": {"fed_dovish": 1, "iran_escalation": -1}, "QQQ": {"fed_dovish": -1, "iran_escalation": -1}, "GLD": {"fed_dovish": -1, "iran_escalation": -1}}.

Does the map point the right way? On triggered days the signal and the asset's own move over the same window agreed 55% of the time (n=22; 50% = no relation).

## Exploratory (not part of the verdict)

| variant | disc. days | disc. mean | conf. days | conf. mean | conf. 90% CI |
|---|---:|---:|---:|---:|---|
| z=1.5 | 8 | -0.22% | 14 | +0.20% | -0.39% to +1.12% |
| z=2.5 | 1 | -1.24% | 3 | -0.39% | -0.90% to +0.12% |
| horizon=3d | 6 | +0.73% | 7 | +1.68% | +0.98% to +2.24% |
| horizon=5d | 2 | +2.21% | 10 | +1.12% | -0.48% to +2.71% |
| asset=SPY | 3 | +0.05% | 6 | +0.54% | -0.27% to +1.62% |
| asset=QQQ | 0 | n/a | 6 | +0.49% | -0.86% to +2.37% |
| asset=GLD | 1 | -2.45% | 2 | +1.03% | -0.78% to +2.84% |
| asset=IWM | 0 | n/a | 0 | n/a |  |
| asset=XLE | 0 | n/a | 0 | n/a |  |

## Data

996 classified Polymarket markets (fed_dovish: 90, iran_escalation: 906), 975 with price history. Signal days 2025-08-14 to 2026-12-18 (344). Days with at least one eligible event: fed_dovish 344, iran_escalation 344. Kraken trades: SPYx 151,797, QQQx 69,042, GLDx 41,832, IWMx 142, XLEx 911.

## How to read it

- Each row is one signal day: the average, over the triggered assets, of direction x next-day return minus the round trip. Entry and exit are volume-weighted prices of actual Kraken trades an hour after the signal is known, never a stale candle close.
- A down signal means sell what you hold and buy back the next day (spot xStocks can't be shorted).
- Power: with ~30-40 confirmation days, only a gross next-day drift of ~0.6% a trade could pass. A FAIL rules out effects that size, not small ones.
