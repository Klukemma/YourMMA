"""Pre-registered specification of the Polymarket calibration study (Study C).

Frozen BEFORE any resolved-market data was pulled: the git commit that adds
this file is its timestamp. The only change allowed after data arrives is a
coverage cutoff (`HISTORY_FROM`) if old markets turn out to have no price
history, and any such change is logged in the report.

Question: do Polymarket favorites (priced 0.80-0.97) pay more than they cost
once the spread and the interest the locked stake could have earned
(carry) are paid?
"""

SPEC = {
    "version": 1,
    # Universe: event topics chosen ex ante (stock-relevant themes). Sports and
    # crypto price markets are out: different microstructure, mostly same-day.
    "tags": ["politics", "economy", "geopolitics", "world", "business", "fed", "tariffs"],
    "end_date_min": "2023-01-01",
    "min_life_days": 3,              # endDate - startDate, known at listing
    "exclude_fees_enabled": True,
    "max_negrisk_legs": 40,
    "negrisk_sum_band": (0.95, 1.10),  # sum of YES legs at t; outside = skip that Monday
    # As-of dates: every Monday 00:00 UTC. Lead = endDate - t (known at t).
    "lead_buckets": {"3-14": (3, 14), "15-60": (15, 60), "61-365": (61, 365)},
    "primary_lead": (3, 60),
    "favorite_band": (0.80, 0.97),
    "stale_hours": 72,               # price at t = last point in (t-72h, t]
    "half_spreads": [0.0, 0.005, 0.01, 0.02],
    "primary_half_spread": 0.01,
    # Entry rule: per event, the FIRST Monday in the lead window whose favorite
    # is in the band; hold to resolution. One observation per event.
    "split_date": "2025-06-30",      # endDate <= split: discovery; after: confirmation
    "bootstrap": {"B": 10000, "seed": 0, "cluster": "iso_week_of_resolution"},
    "pass_rule": "discovery mean > 0 AND confirmation one-sided 95% lower bound > 0",
    "min_confirmation_events": 400,
    "min_confirmation_clusters": 30,
    "resolution": {"yes_at_least": 0.99, "no_at_most": 0.01, "split_band": (0.49, 0.51)},
    "extended_if_closed_after_end_days": 7,
    "history_fidelity_minutes": 1440,
    "HISTORY_FROM": None,            # coverage cutoff, only if the smoke test requires it
}
