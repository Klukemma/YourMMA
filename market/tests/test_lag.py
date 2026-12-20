"""Study A machinery on synthetic data (no network)."""
import numpy as np
import pandas as pd
import pytest

from butterfly.sources import kraken
from butterfly.sources import polymarket as pm
from butterfly.studies import lag
from butterfly.studies.spec_a import SPEC_A


def test_classify_signs():
    c = lag.classify
    assert c("Fed rate cut by March 2026 meeting?") == ("fed_dovish", 1)
    assert c("Will the Fed increase interest rates by 25 bps after the June 2026 meeting?") == ("fed_dovish", -1)
    assert c("Will 1 Fed rate cut happen in 2026?") is None                 # count ladder
    assert c("Will there be no change in Fed interest rates after the June 2026 meeting?") is None
    assert c("Will Powell say \"cut\" during the press conference?") is None
    assert c("US strikes Iran by January 26, 2026?") == ("iran_escalation", 1)
    assert c("Israel x Iran ceasefire broken by October 31?") == ("iran_escalation", 1)
    assert c("Military action against Iran ends by April 5, 2026?") == ("iran_escalation", -1)
    assert c("US x Iran ceasefire continues through October 31?") == ("iran_escalation", -1)
    assert c("Will Iran target shipping on April 3, 2026?") is None          # single-day leg
    assert c("Will fewer than 5 ships be successfully targeted by Iran by March 31?") is None


def test_history_v2_drops_final_point():
    rows = [{"timestamp": 200, "price": 0.6, "resolution_seconds": 43200},
            {"timestamp": 100, "price": 0.5, "resolution_seconds": 43200},
            {"timestamp": 300, "price": 1.0, "resolution_seconds": 0}]
    assert pm.parse_history_v2(rows) == [[100, 0.5], [200, 0.6]]


def test_monday_window_spans_weekend_and_is_scaled():
    mon, tue = pd.Timestamp("2026-03-02"), pd.Timestamp("2026-03-03")
    (d1, a1, b1, s1), (d2, a2, b2, s2) = lag.windows([mon, tue])
    assert a1 == pd.Timestamp("2026-02-28") and b1 == tue and s1 == pytest.approx(3 ** -0.5)
    assert a2 == tue and b2 == pd.Timestamp("2026-03-04") and s2 == 1.0


def _ts(s):
    return int(pd.Timestamp(s, tz="UTC").timestamp())


def test_daily_index_one_leg_per_event_and_filters():
    d = pd.Timestamp("2026-03-03")                      # Tuesday: window 03-03 -> 03-04
    mk = lambda mid, ev, tok, end, sign=1, fam="fed_dovish": {
        "market_id": mid, "event_id": ev, "token": tok, "end": end, "family": fam, "sign": sign}
    markets = [mk("1", "E1", "a", "2026-06-01T00:00:00Z"),           # p 0.50 -> 0.60, closest to 0.5
               mk("2", "E1", "b", "2026-06-01T00:00:00Z"),           # p 0.20 -> 0.90, ignored (not closest)
               mk("3", "E2", "c", "2026-03-10T00:00:00Z"),           # 6 days left: excluded
               mk("4", "E3", "d", "2026-06-01T00:00:00Z", sign=-1),  # 0.40 -> 0.30, sign -1 => +0.10
               mk("5", "E4", "e", "2026-06-01T00:00:00Z")]           # 0.97 at start: out of band
    t0, t1 = _ts("2026-03-03"), _ts("2026-03-04")
    hist = {"a": [[t0, 0.5], [t1, 0.6]], "b": [[t0, 0.2], [t1, 0.9]], "c": [[t0, 0.5], [t1, 0.9]],
            "d": [[t0, 0.4], [t1, 0.3]], "e": [[t0, 0.97], [t1, 0.5]]}
    idx = lag.daily_index(markets, hist, [d])
    assert idx.loc[d, "fed_dovish_events"] == 2
    assert idx.loc[d, "fed_dovish"] == pytest.approx((0.1 + 0.1) / 2)
    assert idx.loc[d, "iran_escalation"] == 0.0


def test_exec_price_falls_back_to_later_hour_and_needs_trades():
    day = pd.Timestamp("2026-03-04")
    base = pd.Timestamp("2026-03-04 01:00", tz="UTC").timestamp()
    trades = pd.DataFrame({"ts": [base + 10, base + 3600 + 1, base + 3600 + 2, base + 3600 + 3],
                           "price": [99.0, 100.0, 102.0, 101.0], "volume": [1, 1, 1, 2], "trade_id": [1, 2, 3, 4]})
    px = lag.exec_prices(kraken.hourly_vwap(trades), [day, pd.Timestamp("2026-03-05")])
    assert px == {day: pytest.approx((100 + 102 + 2 * 101) / 4)}     # 01h has 1 trade -> 02h used


def _synthetic(n=200, seed=0, informative=True):
    rng = np.random.default_rng(seed)
    days = list(pd.bdate_range("2025-09-01", periods=n))
    idx = pd.DataFrame({"fed_dovish": rng.normal(0, 0.02, n), "iran_escalation": 0.0,
                        "fed_dovish_events": 1, "iran_escalation_events": 0}, index=pd.Index(days, name="day"))
    signs = {a: SPEC_A["asset_signs"][a] for a in SPEC_A["primary_assets"]}
    sc = lag.scores(idx, signs)
    rets = {}
    for a in signs:
        drift = np.sign(idx["fed_dovish"].to_numpy()) * 0.01 if informative else 0
        r1 = drift + rng.normal(0, 0.002, n)
        rets[a] = pd.DataFrame({"r1": r1, "r_window": rng.normal(0, 0.01, n)}, index=idx.index)
    return sc, rets


def test_informative_signal_passes_and_noise_does_not():
    sc, rets = _synthetic()
    obs = lag.observations(sc, rets, SPEC_A["primary_assets"], 2.0, 1)
    assert len(obs) > 0 and obs["net"].mean() > 0.005
    split = obs["day"].iloc[len(obs) // 3]
    v = lag.verdict(obs[obs["day"] <= split], obs[obs["day"] > split],
                    {**SPEC_A, "min_confirmation_days": 3, "min_confirmation_clusters": 2})
    assert v["checks"]["discovery mean net > 0"] and v["checks"]["confirmation lower95 > 0"]
    sc, rets = _synthetic(seed=1, informative=False)
    obs = lag.observations(sc, rets, SPEC_A["primary_assets"], 2.0, 1)
    assert obs["net"].mean() < 0                          # pays the round trip for nothing


def test_too_few_days_is_inconclusive():
    sc, rets = _synthetic(n=60)
    obs = lag.observations(sc, rets, SPEC_A["primary_assets"], 2.0, 1)
    v = lag.verdict(obs.iloc[:1], obs.iloc[1:])
    assert v["verdict"] == "INCONCLUSIVE"


def test_z_uses_only_past_days():
    sc, _ = _synthetic(n=80)
    z = sc[("SPY", "z")]
    assert z.iloc[:SPEC_A["z_min_history"]].isna().all()          # warm-up
    assert np.isfinite(z.iloc[-1])
