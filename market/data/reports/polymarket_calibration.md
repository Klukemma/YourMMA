# Polymarket calibration study (Study C)

Generated 2026-12-02T06:07:53+00:00. Spec v1 (pre-registered in `studies/spec.py`).

**Question:** do favorites priced 0.80-0.97 pay more than they cost, once the spread and the interest the locked stake could have earned (carry) are paid?

## Verdict: **FAIL**

| period | events | week-clusters | mean net per share @1c | 90% CI (clustered) | min. detectable |
|---|---:|---:|---:|---|---:|
| discovery | 1352 | 90 | +1.23c | -0.86c to +2.63c | +2.72c |
| confirmation | 1569 | 72 | -0.40c | -3.84c to +1.79c | +4.29c |

Rule: discovery mean > 0 AND confirmation one-sided 95% lower bound > 0; INCONCLUSIVE below 400 confirmation events or 30 clusters.

## Where an apparent edge comes from

- Favorites' raw edge (payoff - price, no costs): **+1.70c** per share
- Interest the stake could have earned meanwhile (carry): +0.34c
- Break-even half-spread (raw edge minus carry): **+1.36c**
- Share of the raw edge that is just carry: 20%
- Real spreads today on in-band open markets: median half-spread **+2.00c**, 75th pct +4.30c, 33% at or below 1c (n=3178)

### Net per share by lead bucket and half-spread (exploratory)

| bucket | n | h=0 | h=0.5c | h=1c | h=2c |
|---|---:|---:|---:|---:|---:|
| 15-60 | 2260 | +1.30c | +0.80c | +0.30c | -0.70c |
| 3-14 | 1575 | +1.51c | +1.01c | +0.51c | -0.49c |
| 61-365 | 1283 | +1.54c | +1.03c | +0.52c | -0.49c |
| primary | 2921 | +1.36c | +0.86c | +0.36c | -0.64c |

### Reliability (primary window): price paid vs how often the favorite won

| price | n | mean price | won |
|---|---:|---:|---:|
| 0.80-0.85 | 688 | 0.824 | 0.839 |
| 0.85-0.90 | 727 | 0.874 | 0.875 |
| 0.90-0.95 | 946 | 0.926 | 0.948 |
| 0.95-0.97 | 560 | 0.961 | 0.991 |

### Splits (exploratory, @1c)

- yes_favorite: n=290, mean -2.97c, 90% CI -6.32c to +0.28c
- no_favorite: n=1829, mean +0.94c, 90% CI -1.54c to +2.55c
- ladder: n=565, mean -0.78c, 90% CI -3.09c to +1.19c
- negrisk: n=237, mean +2.63c, 90% CI -1.20c to +5.20c
- single: n=2119, mean +0.41c, 90% CI -1.83c to +2.02c
- without_extended: n=2825, mean +0.37c, 90% CI -1.48c to +1.76c
- without_disputed: n=2819, mean +1.17c, 90% CI -0.59c to +2.46c

## What it would mean for $200

Cycling $200 through such bets in 10 slices, average hold 33 days (11.2 turns a year): expected **$+8/yr**, standard deviation $65/yr, chance of a losing year ~45%. Bets are assumed independent, which understates the risk. Not counted: USDC deposit/withdrawal costs and whether Polymarket is available to you in Panama.

That is at a 1c half-spread. At 2c, the median half-spread on open markets today: expected **$-16/yr**, standard deviation $65/yr.

## Data

11807 closed events / 96470 markets under tags politics, economy, geopolitics, world, business, fed, tariffs; 31147 price histories; 8039 observations.

Exclusions: missing dates 2, negRisk event: legs never summed to 0.95-1.10 on an in-window Monday 270, negRisk legs missing history 10, no price history 76, unresolved leg 48

History coverage by year the market ended: 2023: 134 markets, 99% with prices, 2024: 3172 markets, 100% with prices, 2025: 12505 markets, 86% with prices, 2026: 15334 markets, 70% with prices, 2027: 2 markets, 100% with prices

## Caveats

- Historical prices are daily last/mid, not prices you could actually trade at; the half-spread columns and the open-market census stand in for that.
- Lifetime volume is never used to pick markets (big volume follows surprises).
- Topics were fixed in advance; sports and crypto price markets are out.
- Markets with trading fees enabled were excluded (spec). Fees switched on for most markets ending from April 2026, so this measures the fee-free era; trading today also pays a taker fee on top of the spread.
