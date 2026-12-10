"""Plan item 11 (experiments/blend_recalibration.py): the transforms, the
point-in-time fit of b, the gates and the pre-registration are tested, not
eyeballed.

The lines that decide whether anything ships are the primary bar (the wider
upper bound below zero), gate (ii)'s point estimate, gate (iii)'s "worse"
rule and the refusal rule of the power de-vig (a de-vig that refused
different pairs would score the arms on different fights). These tests pin
them, prove b is fitted on strictly earlier fights only, and tie the JSON's
verdict to the registered plan and to its own numbers.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import market_blend  # noqa: E402
import parlay_profiles as pp  # noqa: E402
from experiments import blend_recalibration as br  # noqa: E402

AMERICAN = list(range(-1000, -104, 45)) + list(range(100, 1001, 45))


# --- the transforms --------------------------------------------------------

def test_power_devig_refuses_exactly_what_devig_refuses_and_sums_to_one():
    pairs = [(a, b) for a in AMERICAN for b in AMERICAN] + [(None, 120), (-150, None), (0, 100)]
    accepted = 0
    for a, b in pairs:
        prop, powr = market_blend.devig(a, b), br.power_devig(a, b)
        assert (prop is None) == (powr is None), (a, b)
        if powr is not None:
            accepted += 1
            assert powr + br.power_devig(b, a) == pytest.approx(1.0, abs=1e-12)
            assert 0.0 < powr < 1.0
    assert accepted > 50


def test_power_devig_takes_more_margin_from_the_longshot():
    # a priced book (margin > 0): the favourite keeps more than in proportion
    fav, dog = -300, 240
    assert br.power_devig(fav, dog) > market_blend.devig(fav, dog)
    assert br.power_devig(dog, fav) < market_blend.devig(dog, fav)
    # no margin: the two rules agree
    assert br.power_devig(100, 100) == pytest.approx(0.5)
    ia, ib = br.power_from_implied(0.25, 0.75)
    assert (ia, ib) == pytest.approx((0.25, 0.75))


def test_power_devig_decimal_keeps_the_parlay_contract():
    for a, b in [(1.5, 2.6), (1.9, 1.9), (2.1, 2.1), (1.2, 1.2), (None, 2.0), (1.0, 3.0),
                 (float("nan"), 2.0), (1.08, 8.0)]:
        prop, powr = pp.devig(a, b), br.power_devig_decimal(a, b)
        assert (prop is None) == (powr is None), (a, b)
        if powr is not None:
            assert sum(powr) == pytest.approx(1.0, abs=1e-12)


def test_slope_is_symmetric_fixed_at_a_half_and_clipped():
    p = np.linspace(0.02, 0.98, 49)
    for b in (0.7, 1.0, 1.3374, 2.5):
        assert br.slope(1 - p, b) == pytest.approx(1 - br.slope(p, b), abs=1e-12)
        assert br.slope(0.5, b) == pytest.approx(0.5)
    assert br.slope(p, 1.0) == pytest.approx(p, abs=1e-12)
    assert br.slope(0.99, 1.3374) == pytest.approx(0.99)      # clipped as blend() clips
    assert br.slope(0.01, 1.3374) == pytest.approx(0.01)
    # a slope never moves a pick across a half
    assert ((br.slope(p, 1.33) > 0.5) == (p > 0.5)).all()


def test_fit_b_recovers_a_known_slope():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.15, 0.85, 60000)
    y = (rng.uniform(size=p.size) < br.sigmoid(1.33 * br.logit(p))).astype(float)
    assert br.fit_b(p, y) == pytest.approx(1.33, abs=0.04)
    assert br.B_BOUNDS[0] <= br.fit_b(p, 1 - y) <= br.B_BOUNDS[1]


# --- point in time ---------------------------------------------------------

def test_b_is_fitted_on_strictly_earlier_dates_and_needs_200_fights(monkeypatch):
    days = pd.to_datetime(["2020-01-04"] * 150 + ["2020-01-11"] * 150 + ["2020-01-18"] * 150)
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, len(days))
    y = (rng.uniform(size=len(days)) < p).astype(float)
    seen = []
    real = br.fit_b

    def spy(pp_, yy):
        seen.append(len(pp_))
        return real(pp_, yy)

    monkeypatch.setattr(br, "fit_b", spy)
    cuts = pd.to_datetime(["2020-01-11", "2020-01-18", "2020-01-19"])
    table = br.b_by_cutoff(days, p, y, cuts)
    assert np.isnan(table[pd.Timestamp("2020-01-11")][0])        # 150 < 200: no b
    assert table[pd.Timestamp("2020-01-11")][1] == 150
    assert table[pd.Timestamp("2020-01-18")][1] == 300            # same-day fights excluded
    assert table[pd.Timestamp("2020-01-19")][1] == 450
    assert seen == [300, 450]


def test_attach_arms_fits_each_events_b_on_earlier_closing_priced_fights_only(monkeypatch):
    rng = np.random.default_rng(1)
    dates = pd.to_datetime(np.repeat(pd.date_range("2019-01-05", periods=12, freq="7D"), 40))
    n = len(dates)
    f = pd.DataFrame({"date": dates, "y": (rng.uniform(size=n) < 0.5).astype(float)})
    f["ship_close"] = rng.uniform(0.2, 0.8, n)
    f["pow_close"] = np.clip(f["ship_close"] + 0.01, 0.01, 0.99)
    f["ship_open"], f["pow_open"] = f["ship_close"], f["pow_close"]
    f["priced_close"] = rng.uniform(size=n) < 0.8
    calls = []
    real = br.b_by_cutoff

    def spy(train_dates, train_p, train_y, cutoffs, **kw):
        out = real(train_dates, train_p, train_y, cutoffs, **kw)
        for c, (_, k) in out.items():
            calls.append((c, k))
        return out

    monkeypatch.setattr(br, "b_by_cutoff", spy)
    out, paths = br.attach_arms(f, "event")
    pool = f[f["priced_close"]]
    for c, k in calls:
        assert k == int((pool["date"] < c).sum())
    # no b before 200 earlier priced fights; then every arm has a value
    has_b = np.isfinite(out["b_S"].to_numpy())
    earlier = np.array([(pool["date"] < d).sum() for d in f["date"]])
    assert (has_b == (earlier >= br.MIN_B_TRAIN)).all()
    assert out.loc[has_b, ["p_S_close", "p_SP_close", "p_P_close"]].notna().all().all()
    assert out["p_P_close"].equals(f["pow_close"])


def test_quarter_cutoff_is_the_first_day_of_the_calendar_quarter():
    q = br.quarter_start(pd.to_datetime(["2024-02-17", "2024-04-01", "2024-12-31"]))
    assert list(q) == list(pd.to_datetime(["2024-01-01", "2024-04-01", "2024-10-01"]))


# --- the gates -------------------------------------------------------------

def test_gate_iii_worse_rule():
    ship = {"a": {"roi": 0.10}, "b": {"roi": -0.2}, "c": {"roi": None}, "d": {"roi": 0.3}}
    arm = {"a": {"roi": 0.10}, "b": {"roi": -0.21}, "c": {"roi": -1.0}, "d": {"roi": None}}
    assert br.worse_profiles(arm, ship, ["a", "b", "c", "d"]) == ["b", "d"]


def test_parlay_injection_at_b_equal_one_rebuilds_the_shipped_blend():
    from experiments import parlay_legs
    legs = pd.read_csv(parlay_legs.OUT)
    legs = legs[legs["date"].between("2017-01-01", "2017-02-28")].reset_index(drop=True)
    ones = {"S": {pd.Timestamp(d): (1.0, 999) for d in legs["date"].unique()}}
    blends = br.parlay_blends(legs, "S", ones)
    assert blends
    for r in legs.itertuples(index=False):
        mk = pp.devig(r.dec_red, r.dec_blue)
        if mk is None:
            assert r.fight_id not in blends
        else:
            assert blends[r.fight_id] == pytest.approx(market_blend.blend(r.p_model, mk[0]),
                                                       abs=1e-12)


def test_run_parlays_puts_the_core_devig_back_and_matches_shipped_at_b_one():
    from experiments import parlay_legs
    legs = pd.read_csv(parlay_legs.OUT)
    legs = legs[legs["date"].between("2017-01-01", "2017-03-31")].reset_index(drop=True)
    before = pp.devig
    ones = {"S": {pd.Timestamp(d): (1.0, 999) for d in legs["date"].unique()}}
    shipped = br.run_parlays(legs, "shipped", ones)
    same = br.run_parlays(legs, "S", ones)
    br.run_parlays(legs, "P", ones)
    assert pp.devig is before is br._PP_DEVIG
    key = lambda rows: [(r["profile"], r["event"], r["legs"], r["status"]) for r in rows]  # noqa: E731
    assert key(same["rows"]) == key(shipped["rows"])


def test_failure_model_and_market_blend_share_one_devig_rule_today():
    for a, b in [(-150, 130), (-400, 310), (120, -140), (-110, -110), (250, -320)]:
        assert br.failure_model_market(a, b) == pytest.approx(market_blend.devig(a, b),
                                                              abs=1e-12)


# --- pre-registration and the reported verdict ----------------------------

def test_the_registered_plan_hash_matches_the_docstring_the_json_and_the_shadow():
    registered = json.loads(br.PLAN_FILE.read_text())
    assert registered["sha256"] == br.plan_sha256()
    shadow = json.loads(br.SHADOW_FILE.read_text())
    assert shadow["plan_sha256"] == registered["sha256"]
    assert shadow["cutoff"] == "2026-12-12"
    assert br.B_BOUNDS[0] < shadow["b_S"] < br.B_BOUNDS[1]
    reported = json.loads(br.OUT.read_text())
    assert reported["plan"] == br.__doc__
    assert reported["plan_sha256"] == registered["sha256"]
    assert reported["family"] == 3 and reported["alpha"] == pytest.approx(0.05 / 3)
    assert reported["draws"] == 4000
    assert reported["shadow_ufc335"]["b_S"] == shadow["b_S"]


def test_check_plan_registers_once_and_refuses_a_changed_plan(tmp_path):
    sidecar = tmp_path / "plan.sha256"
    first = br.check_plan(sidecar)
    assert first["sha256"] == br.plan_sha256()
    assert br.check_plan(sidecar)["sha256"] == first["sha256"]
    moved = br.__doc__.replace("alpha = 0.05 / 3", "alpha = 0.05", 1)
    assert br.plan_text(moved) != br.plan_text()
    with pytest.raises(SystemExit):
        br.check_plan(sidecar, doc=moved)
    annotated = br.__doc__ + "\n  * a later note\n"
    assert br.check_plan(sidecar, doc=annotated)["sha256"] == first["sha256"]


def test_the_reported_verdict_follows_the_registered_rules_from_its_own_numbers():
    r = json.loads(br.OUT.read_text())
    eligible = []
    for arm in br.ARMS:
        prim = r["primary"]["arms"][arm]["delta"]["log_loss"]
        d = r["primary"]["arms"][arm]["delta"]["log_loss"]
        assert d["high"] == max(d["event_high"], d["fighter_high"])
        g1 = prim["high"] < 0
        g2 = r["gate_ii_opening"]["arms"][arm]["delta"]["log_loss"]["mean"] <= 0
        g3 = not r["gate_iii_parlays"]["arms"][arm]["worse"]
        g4 = r["gate_iv_devig"]["arms"][arm]["passes"]
        v = r["verdict"][arm]
        assert v["i_primary"] == ("PASS" if g1 else "FAIL")
        assert v["ii_opening"] == ("PASS" if g2 else "FAIL")
        assert v["iii_parlays"] == ("PASS" if g3 else "FAIL")
        ok = g1 and g2 and g3 and (g4 if g4 is not None else True)
        assert v["eligible_to_ship"] == ok
        if ok:
            eligible.append(arm)
    assert r["eligible"] == eligible
    assert (r["ship_arm"] is None) == (not eligible)
    # the parlay re-run's shipped arm is the committed record, unmoved
    assert r["gate_iii_parlays"]["shipped_rerun_reproduces_committed_json"] is True
    assert r["primary"]["n"] == 3186 and r["gate_ii_opening"]["n"] == 2239


def test_no_arm_eligible_means_the_shipped_blend_is_untouched():
    r = json.loads(br.OUT.read_text())
    if r["eligible"]:
        pytest.skip("an arm is eligible; the ship commit carries its own tests")
    # the shipped number is still the plain 0.75 proportional blend
    assert market_blend.MARKET_WEIGHT == 0.75
    assert market_blend.blend(0.6, market_blend.devig(-200, 170)) == pytest.approx(
        np.clip(0.25 * 0.6 + 0.75 * market_blend.devig(-200, 170), 0.01, 0.99))
    assert not [n for n in dir(market_blend) if "SLOPE" in n.upper() or "RECAL" in n.upper()]
