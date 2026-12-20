"""Pre-registered specification of Study A: do xStocks keep moving after a
Polymarket odds jump?

Frozen BEFORE any Polymarket price path or xStock return was looked at for
this study. The git commit that adds this file is its timestamp. Read before
freezing: the market list (question wording, dates, legs) to write the
family rules, a timestamp check on Polymarket's API, and Kraken trade counts
per hour. None of that involved price changes around events.

Question: when the odds on a macro event jump (Fed cuts, US-Iran
escalation), does the related xStock keep moving the expected way over the
next day, by more than the ~0.3% a Kraken Pro round trip costs?

Design history: drafted, then critiqued once by an independent reviewer
(stale entry prices, time-decay artefacts in "by date" ladders, ladder-size
bias, power). Every accepted change is reflected below. Not adopted, for lack
of data: testing on the underlying ETFs' official open/close and starting in
2024. There is no reachable source of exchange prices (Tiingo key declined;
Yahoo and Stooq refuse scripts), and xStocks only exist from 2025-08.

Timestamp check (2026-12-20, before freezing). Polymarket's data-api v2
prices-history gives 12h buckets for old markets. On 12 liquid open markets,
the 12h value stamped T was compared with the minute series. Where the price
at T differed from the price at T+12h (94 cases), the stamp matched the price
at T 89 times and the price at T+12h once. So a stamp is a snapshot as of T:
the value at 00:00 UTC is known at 00:00 UTC.

Direction: up means "buy". Down means "sell and buy back next day" for someone
who holds the xStock (spot xStocks can't be shorted here). The arithmetic is
the same, so both count.

Change log (rules never changed after data arrived):
  2026-12-20 v2 result: INCONCLUSIVE. Only 12 signal days had executable
    prices, because xStocks barely traded at 01:00-04:00 UTC before
    ~Sept 2026 (since then, 90%+ of days have prices). Added a FORWARD
    holdout: the same rules, on signal days from 2026-12-21, judged
    on their own. No other change. Re-run the study later; both APIs keep
    history.

The author's training data runs to mid-2026, so the discovery period is
within what the author may know. The rules are mechanical and were written
from question text only, and the confirmation period runs past that knowledge.
"""

SPEC_A = {
    "version": 2,
    "window": ("2025-08-14", "2026-12-18"),     # SPYx listed 2025-08-14
    "split_date": "2026-03-31",                 # signal day d <= split: discovery; after: confirmation
    "forward_from": "2026-12-21",               # forward holdout (added after the v2 result, rules unchanged)
    "forward_pass_rule": ["forward one-sided 95% lower bound of mean net > 0",
                          "forward 90% lower bound of (net - always-long-net) > 0",
                          "forward mean net > 0 without its best cluster"],
    # --- markets --------------------------------------------------------------
    "tags": ["economy", "fed", "tariffs", "geopolitics", "politics", "business", "world", "finance",
             "trade-war", "inflation", "oil"],
    "families": {
        "fed_dovish": {
            "require": r"\bfed\b|\bfomc\b|federal reserve",
            "exclude": (r"\bsay\b|\bsaid\b|mention|dissent|\bchair\b|nominee|derivative|\bflips?\b|how many|"
                        r"\d+\+? (?:or more )?fed rate (?:cut|hike)s?|\bno fed rate|pause|[–-](?:cut|hike|pause)|"
                        r"(?:cut|hike)[–-]|central bank|bank of|\becb\b|no change"),
            # first matching rule wins; sign = +1 when YES means easier policy
            "rules": [(r"\b(?:decrease|decreases|cut|cuts)\b", +1),
                      (r"\b(?:increase|increases|hike|hikes)\b", -1)],
        },
        "iran_escalation": {
            "require": r"\biran",
            "exclude": (r"\bsay\b|\bsaid\b|mention|headline|supreme leader|\brial|minister|\bvisit|enter iran|"
                        r"election|protest|regime|leader of iran|text of|\bnext\b|\bsign\b|be in (?:a|the)\b|"
                        r"funding|\bcap\b|unsc|\d+\s*[–-]\s*\d+|\d+\+|fewer than|less than|\bno (?:countries|ships|strikes)\b|"
                        r"head of state|warsh|fed chair|"
                        r"\bon (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w* \d"),     # single-day legs
            # order matters: "ceasefire broken" is escalation; "end of blockade" /
            # "military action ends" are de-escalation though they contain escalation words
            "rules": [(r"broken|collapse|violat", +1),
                      (r"ceasefire|peace|agreement|\bdeal\b|talks|negotiat|\bends?\b|\bended\b|lift", -1),
                      (r"strike|attack|target|military action|invade|invasion|blockade|hormuz|\bwar\b|bomb|"
                       r"missile|nuclear test", +1)],
        },
    },
    # A leg counts on day d only if, at both ends of the day's window:
    "price_band": (0.05, 0.95),                 # previous AND current price inside
    "min_days_left": 10,                        # endDate - window end >= 10 days (kills expiry decay)
    "drop_resolution_points": True,             # API's final point (resolution_seconds 0) is not a snapshot
    "stale_hours": 36,                          # snapshot = last point at or before T, no older than this
    # --- signal ---------------------------------------------------------------
    # Window for signal day d: 00:00 UTC d -> 00:00 UTC d+1 (24h, fixed). Monday's
    # window is Sat 00:00 -> Tue 00:00 (weekend included) and its moves are scaled
    # by 1/sqrt(3). d runs over weekdays with a SPYx candle.
    # Per event: ONE leg, the eligible leg whose previous price is closest to 0.5.
    # Event move = rule sign * (p_now - p_prev). Family index = MEAN of event
    # moves over events with an eligible leg (0 if none).
    # Asset score = sum over families of asset_sign * family index.
    # Trigger: |score| / sd(score over the previous 60 signal days, all of them,
    # including zeros) >= z_threshold, needing 40+ prior days, so the first
    # weeks are warm-up.
    "weekend_scale": 3 ** -0.5,
    "z_threshold": 2.0,
    "z_lookback": 60,
    "z_min_history": 40,
    "exploratory_z": [1.5, 2.5],
    "asset_signs": {
        "SPY": {"fed_dovish": +1, "iran_escalation": -1},
        "QQQ": {"fed_dovish": +1, "iran_escalation": -1},
        "GLD": {"fed_dovish": +1, "iran_escalation": +1},
        "IWM": {"fed_dovish": +1, "iran_escalation": -1},
        "XLE": {"fed_dovish": 0, "iran_escalation": +1},
    },
    "primary_assets": ["SPY", "QQQ", "GLD"],
    "exploratory_assets": ["IWM", "XLE"],       # listed in 2026, thin; ITA dropped (~1 trade a day)
    # --- outcome --------------------------------------------------------------
    # Prices from Kraken's trade history, never the candle close (often stale).
    # Entry: volume-weighted price of trades in [01:00, 02:00) UTC on d+1; if
    # fewer than 3 trades, the first later hour up to 04:00 with 3+ trades;
    # otherwise the observation is skipped. Exit: the same rule k trading days
    # later.
    "entry_hour_utc": 1,
    "entry_max_hour_utc": 4,
    "min_trades_in_hour": 3,
    "horizon_days": 1,
    "exploratory_horizons": [3, 5],
    "cost_per_side": 0.0015,                    # Kraken Pro taker 0.10% + half-spread/slippage
    # Observation unit: one per signal day = equal-weight mean, over the primary
    # assets that triggered that day, of direction * return - 2 * cost.
    "cluster": "two-week blocks of the signal day (Monday-aligned, from 2025-08-11)",
    "bootstrap": {"B": 10000, "seed": 0},
    "pass_rule": [
        "discovery mean net > 0",
        "confirmation one-sided 95% lower bound of mean net > 0",
        "confirmation 90% lower bound of (net - always-long-net on the same days) > 0",
        "confirmation mean net still > 0 after dropping the single best cluster",
    ],
    "min_confirmation_days": 30,
    "min_confirmation_clusters": 12,            # ~19 two-week blocks exist after the split
    # Reported, not part of the verdict:
    "baselines": [
        "always long on the same days",
        "momentum: direction = sign of the asset's own return over the signal window",
        "sign-flipped signal",
        "placebo: score of day d-2 used for day d (must look like zero)",
        "signs learned from discovery-period same-day correlation, frozen, applied to confirmation",
    ],
    # Power, stated before data: SPY daily sd ~1.1%, ~30-40 confirmation days
    # -> clustered SE ~0.17-0.2%. The lower bound clears 0 only if mean net
    # >= ~0.3%, i.e. gross drift >= ~0.6% a trade. A FAIL rules out effects of
    # that size, not small ones.
    "mde_gross_note": 0.006,
}
