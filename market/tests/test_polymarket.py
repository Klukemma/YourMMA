"""Offline tests for the Polymarket source and Study C (hand-written fixtures)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from butterfly.sources import polymarket as pm
from butterfly.studies import calibration as cal
from butterfly.studies.spec import SPEC

UTC = timezone.utc


def ts(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp())


def mkt(eid="E1", mid="M1", token="T1", prices=("1", "0"), start="2025-09-01T00:00:00Z",
        end="2025-10-31T00:00:00Z", closed_time="2025-11-01 12:00:00+00", neg=False, n_legs=1,
        is_closed=True, **kw):
    m = {"event_id": eid, "event_title": "t", "neg_risk": neg, "n_legs": n_legs, "tags": ["politics"],
         "market_id": mid, "condition_id": "0x" + mid, "question": "q", "token": token,
         "outcomes": ["Yes", "No"], "outcome_prices": [float(p) for p in prices],
         "start": start, "end": end, "closed_time": closed_time, "game_start": None, "closed": is_closed,
         "uma_status": "resolved", "uma_statuses": '["proposed"]', "fees": False,
         "best_bid": None, "best_ask": None, "last_trade": None, "volume": 1000.0}
    m.update(kw)
    return m


def daily(start, days, p):
    """daily points at 00:00:30 UTC; p is a number or a function of the day index"""
    t0 = ts(start) + 30
    return [[t0 + 86400 * i, p(i) if callable(p) else p] for i in range(days)]


# ---------- parsing ----------

def test_parse_time_handles_gamma_formats():
    assert pm.parse_time("2026-02-04 12:01:44+00") == datetime(2026, 2, 4, 12, 1, 44, tzinfo=UTC)
    assert pm.parse_time("2025-12-31T00:00:00Z") == datetime(2025, 12, 31, tzinfo=UTC)
    assert pm.parse_time(None) is None and pm.parse_time("garbage") is None


def test_parse_event_keeps_token_zero_and_flags():
    e = {"id": 7, "title": "T", "negRisk": True, "tags": [{"slug": "politics"}],
         "markets": [{"id": 1, "conditionId": "0xa", "question": "A?", "clobTokenIds": '["111", "222"]',
                      "outcomes": '["Yes", "No"]', "outcomePrices": '["0", "1"]', "startDate": "2025-01-01T00:00:00Z",
                      "endDate": "2025-02-01T00:00:00Z", "closedTime": "2025-02-02 00:00:00+00", "closed": True,
                      "feesEnabled": False, "volumeNum": 5}]}
    [r] = pm.parse_event(e)
    assert r["token"] == "111" and r["neg_risk"] and r["outcome_prices"] == [0.0, 1.0] and r["event_id"] == "7"


@pytest.mark.parametrize("prices,closed,expect", [
    (("1", "0"), True, "yes"), (("0", "1"), True, "no"), (("0.5", "0.5"), True, "split"),
    (("0", "0"), True, "unresolved"), (("0.7", "0.3"), True, "unresolved"), (("1", "0"), False, "unresolved"),
])
def test_resolve(prices, closed, expect):
    assert pm.resolve(mkt(prices=prices, is_closed=closed))[0] == expect


def test_resolve_flags_extended_and_disputed():
    _, f = pm.resolve(mkt(end="2025-10-01T00:00:00Z", closed_time="2025-10-20 00:00:00+00", uma_statuses='["disputed"]'))
    assert f["extended"] and f["disputed"]


def test_price_at_uses_past_only_and_refuses_stale():
    pts = [[ts("2025-09-01T00:00:00"), 0.5], [ts("2025-09-03T00:00:00"), 0.9]]
    t = datetime(2025, 9, 2, 12, tzinfo=UTC)
    assert pm.price_at(pts, t) == 0.5                                  # never the future 0.9
    assert pm.price_at(pts, datetime(2025, 9, 8, tzinfo=UTC)) is None  # 5 days stale
    assert pm.price_at(pts, datetime(2025, 8, 30, tzinfo=UTC)) is None


def test_candidate_rules():
    assert pm.candidate(mkt(), SPEC)[0]
    assert pm.candidate(mkt(fees=True), SPEC) == (False, "fees enabled")
    assert pm.candidate(mkt(start="2025-10-30T00:00:00Z"), SPEC)[1] == "shorter than min life"
    assert pm.candidate(mkt(neg=True, n_legs=41), SPEC)[1] == "too many negRisk legs"
    assert pm.candidate(mkt(end="2022-06-01T00:00:00Z", start="2022-01-01T00:00:00Z"), SPEC)[1] == "ended before window"


def test_in_sample_is_deterministic():
    picks = [pm.in_sample(str(i), 30) for i in range(2000)]
    assert picks == [pm.in_sample(str(i), 30) for i in range(2000)]
    assert 0.25 < np.mean(picks) < 0.35


# ---------- study C ----------

def _obs(markets, hist, dtb3=None):
    df, excl = cal.observations(markets, hist, dtb3)
    return df, excl


def test_single_market_entry_payoff_and_carry():
    m = mkt(prices=("1", "0"))                                  # YES won
    hist = {"T1": daily("2025-09-01T00:00:00", 70, 0.90)}
    dtb3 = pd.Series([5.0], index=pd.DatetimeIndex(["2025-08-01"]))
    df, _ = _obs([m], hist, dtb3)
    p = df[df["bucket"] == "primary"].iloc[0]
    # first Monday with lead <= 60: endDate 10-31, so lead<=60 from 2025-09-01 (Monday, lead 60)
    assert p["asof"] == "2025-09-08"         # 09-01 00:00 has no price yet (first point 00:00:30)
    hold = (datetime(2025, 11, 1, 12, tzinfo=UTC) - datetime(2025, 9, 8, tzinfo=UTC)).total_seconds() / 86400
    carry = (0.90 + 0.01) * 0.05 * hold / 365
    assert p["net_0.01"] == pytest.approx(1 - 0.90 - 0.01 - carry)
    assert p["side_yes"] is True or p["side_yes"] == True     # noqa: E712


def test_no_favorite_is_the_mirror_trade():
    yes = mkt(prices=("1", "0"))
    no = mkt(eid="E2", mid="M2", token="T2", prices=("0", "1"))
    hist = {"T1": daily("2025-09-01T00:00:00", 70, 0.90), "T2": daily("2025-09-01T00:00:00", 70, 0.10)}
    df, _ = _obs([yes, no], hist)
    a = df[(df.event_id == "E1") & (df.bucket == "primary")].iloc[0]
    b = df[(df.event_id == "E2") & (df.bucket == "primary")].iloc[0]
    assert a["q"] == pytest.approx(b["q"]) and a["net_0.01"] == pytest.approx(b["net_0.01"])
    assert b["side_yes"] == False                               # noqa: E712


def test_one_observation_per_event_per_bucket():
    m = mkt()
    hist = {"T1": daily("2025-09-01T00:00:00", 70, 0.90)}
    df, _ = _obs([m], hist)
    assert df.groupby(["event_id", "bucket"]).size().max() == 1


def test_no_asof_after_settlement_or_inside_last_three_days():
    # early resolution: closed 09-20 while endDate is 10-31
    m = mkt(closed_time="2025-09-20 00:00:00+00")
    hist = {"T1": daily("2025-09-01T00:00:00", 70, 0.90)}
    df, _ = _obs([m], hist)
    assert (pd.to_datetime(df["asof"]) <= pd.Timestamp("2025-09-19")).all()


def test_sports_asof_stays_before_game_start():
    m = mkt(game_start="2025-09-10 00:00:00+00")
    hist = {"T1": daily("2025-09-01T00:00:00", 70, 0.90)}
    df, _ = _obs([m], hist)
    assert (pd.to_datetime(df["asof"]) < pd.Timestamp("2025-09-10")).all()


def test_out_of_band_never_enters():
    m = mkt()
    hist = {"T1": daily("2025-09-01T00:00:00", 70, 0.60)}
    df, _ = _obs([m], hist)
    assert df.empty


def test_negrisk_takes_top_leg_and_keeps_it_after_a_flip():
    legs = [mkt(eid="N", mid="A", token="A", prices=("0", "1"), neg=True, n_legs=3),   # favorite that LOST
            mkt(eid="N", mid="B", token="B", prices=("1", "0"), neg=True, n_legs=3),
            mkt(eid="N", mid="C", token="C", prices=("0", "1"), neg=True, n_legs=3)]
    hist = {
        "A": daily("2025-09-01T00:00:00", 70, lambda i: 0.85 if i < 20 else 0.10),
        "B": daily("2025-09-01T00:00:00", 70, lambda i: 0.10 if i < 20 else 0.85),
        "C": daily("2025-09-01T00:00:00", 70, 0.05),
    }
    df, _ = _obs(legs, hist)
    p = df[df.bucket == "primary"].iloc[0]
    assert p["kind"] == "negrisk" and p["q"] == pytest.approx(0.85) and p["payoff"] == 0.0


def test_negrisk_skips_mondays_with_bad_sum():
    legs = [mkt(eid="N", mid="A", token="A", neg=True, n_legs=2),
            mkt(eid="N", mid="B", token="B", prices=("0", "1"), neg=True, n_legs=2)]
    hist = {"A": daily("2025-09-01T00:00:00", 70, 0.90), "B": daily("2025-09-01T00:00:00", 70, 0.40)}
    df, excl = _obs(legs, hist)                     # sum 1.30: never valid
    assert df.empty and sum(v for k, v in excl.items() if "never summed" in k) == 1


def test_ladder_averages_in_band_legs():
    legs = [mkt(eid="L", mid="A", token="A", prices=("1", "0"), n_legs=2),
            mkt(eid="L", mid="B", token="B", prices=("0", "1"), n_legs=2)]
    hist = {"A": daily("2025-09-01T00:00:00", 70, 0.90), "B": daily("2025-09-01T00:00:00", 70, 0.85)}
    df, _ = _obs(legs, hist)
    p = df[df.bucket == "primary"].iloc[0]
    # A: YES fav at .90 wins (1); B: YES fav at .85 loses (0)
    assert p["kind"] == "ladder" and p["n_legs_used"] == 2
    assert p["q"] == pytest.approx(0.875) and p["payoff"] == pytest.approx(0.5)


def test_unresolved_events_are_excluded_and_counted():
    df, excl = _obs([mkt(prices=("0.7", "0.3"))], {"T1": daily("2025-09-01T00:00:00", 70, 0.9)})
    assert df.empty and excl.get("unresolved leg") == 1


def test_cluster_bootstrap_width_follows_clusters_not_rows():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 20)
    x_many = rng.normal(0, 1, 400)
    x_dup = np.repeat(base, 20)                          # 20 clusters of identical values
    w_many = np.std(cal.cluster_bootstrap(x_many, np.arange(400), B=2000))
    w_dup = np.std(cal.cluster_bootstrap(x_dup, np.repeat(np.arange(20), 20), B=2000))
    assert w_dup > 3 * w_many


def test_primary_is_inconclusive_below_minimum_n():
    df = pd.DataFrame({"bucket": ["primary"] * 20, "period": ["discovery"] * 10 + ["confirmation"] * 10,
                       "net_0.01": [0.02] * 20, "cluster": [f"w{i}" for i in range(20)]})
    assert cal.primary(df)["verdict"] == "INCONCLUSIVE"


def test_primary_pass_and_fail():
    n = 500
    rng = np.random.default_rng(1)
    mk = lambda mean: pd.DataFrame({
        "bucket": ["primary"] * (2 * n), "period": ["discovery"] * n + ["confirmation"] * n,
        "net_0.01": rng.normal(mean, 0.05, 2 * n), "cluster": [f"w{i % 60}" for i in range(2 * n)]})
    assert cal.primary(mk(0.02))["verdict"] == "PASS"
    assert cal.primary(mk(-0.02))["verdict"] == "FAIL"


def test_spread_census_only_counts_in_band_markets():
    rows = [{"best_bid": 0.89, "best_ask": 0.91}, {"best_bid": 0.40, "best_ask": 0.60}, {"best_bid": 0.08, "best_ask": 0.12}]
    s = cal.spread_census(rows)
    assert s["n"] == 2 and s["median_half_spread"] == pytest.approx(0.015)
