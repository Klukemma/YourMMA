"""LIKELIEST v3 (C1-17, sameday.py's "LIKELIEST v3"): the same pool and band
as LIKELIEST v2, ranked by the price-implied return, with a skip line - and
its pre-registered test (experiments/sameday_v3_test.py)."""
import json
import math
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "experiments"))

import sameday as sdy  # noqa: E402

DAY = "2026-11-14"


def W(key, p, dec, margin, sport="Soccer"):
    """A winner leg whose event's book is 1 + margin (proportional no-vig:
    p_market x decimal = 1 / (1 + margin))."""
    return sdy.market_leg(sport, key, DAY, f"{key} event", f"{key} pick", p, dec, "1X2",
                          p_market=1.0 / (dec * (1 + margin)), kickoff=f"{DAY}T18:00:00Z")


def test_v3_takes_the_in_band_ticket_that_pays_the_least_margin():
    # a: the likeliest pair pays 3.15x at 8% margin a leg; b: a pair at 2% a leg
    legs = [W("a1", 0.62, 1.75, 0.08), W("a2", 0.61, 1.80, 0.08), W("b1", 0.56, 1.80, 0.02),
            W("b2", 0.55, 1.78, 0.02)]
    v2 = sdy.build_likeliest_v2(legs)
    v3 = sdy.build_likeliest_v3(legs, skip_at=None)
    assert {l["key"] for l in v2["legs"]} == {"Soccer:a1", "Soccer:a2"}
    assert {l["key"] for l in v3["legs"]} == {"Soccer:b1", "Soccer:b2"}
    assert math.isclose(v3["implied_return"], 1 / 1.02 ** 2 - 1, rel_tol=1e-9)
    assert sdy.BAND[0] <= v3["multiplier"] <= sdy.BAND[1] and v3["version"] == sdy.V3_VERSION


def test_v3_keeps_the_v2_pool_the_chance_floor_and_winner_legs_only():
    legs = [W("a1", 0.62, 1.75, 0.08), W("a2", 0.61, 1.80, 0.08), W("low", 0.45, 2.0, 0.0)]
    legs.append(sdy.market_leg("Soccer", "ou", DAY, "e", "Over", 0.6, 1.8, "OU25", p_market=0.6 / 1.0 * (1 / 1.08)))
    t = sdy.build_likeliest_v3(legs, skip_at=None)
    assert {l["key"] for l in t["legs"]} == {"Soccer:a1", "Soccer:a2"}


def test_the_skip_line_says_the_margin_from_the_tickets_own_prices():
    legs = [W("a1", 0.62, 1.75, 0.08), W("a2", 0.61, 1.80, 0.08)]
    t = sdy.build_likeliest_v3(legs, skip_at=-0.10)
    assert t["skip"] and t["skip_reason"] == f"Skip today: the best ticket pays {-t['implied_return']:.1%} in margin"
    assert not sdy.build_likeliest_v3(legs, skip_at=-0.20)["skip"]


def test_until_the_test_passes_nothing_is_skipped_and_no_line_is_set():
    """SKIP_AT is written only by a passing sameday_v3_test.json."""
    out = ENGINE / "experiments" / "sameday_v3_test.json"
    passed = out.exists() and json.loads(out.read_text())["verdict"]["pass"]
    if not passed:
        assert sdy.SKIP_AT is None
        assert not sdy.build_likeliest_v3([W("a1", 0.62, 1.75, 0.3), W("a2", 0.61, 1.80, 0.3)])["skip"]
    else:
        assert math.isclose(sdy.SKIP_AT, json.loads(out.read_text())["skip_at"], abs_tol=5e-5)


def test_the_plan_is_registered_and_states_its_power():
    import sameday_v3_test as vt
    text = " ".join(vt.plan_text().split())
    assert "Smallest detectable effect" in text and "GAIN >= 0.01" in text and "COVERAGE >= 0.70" in text
    stored = json.loads(vt.PLAN_FILE.read_text())
    assert stored["sha256"] == vt.plan_sha256()


def test_the_run_is_the_registered_plans_and_the_readme_follows_its_verdict():
    import sameday_v3_test as vt
    r = json.loads(vt.OUT.read_text())
    assert r["plan_sha256"] == json.loads(vt.PLAN_FILE.read_text())["sha256"]
    ok = all(r["periods"][p]["gain"] >= vt.GAIN_MIN and r["periods"][p]["coverage"] >= vt.COVERAGE_MIN
             for p in vt.PERIODS) and r["guard"]["lower_90"] > vt.GUARD
    assert r["verdict"]["pass"] == ok
    readme = (ENGINE.parent / "README.md").read_text()
    if not ok:
        assert "so it failed and nothing live builds it" in readme
