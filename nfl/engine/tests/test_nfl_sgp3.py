"""C1-02 (nfl_sgp3.py): v3 changes MEDIUM only - the pick's-team TD and the
OVER unless the UNDER beats it by more than UNDER_BY - and drops SMALL's
fallback; the shadow is v3's MEDIUM where it differs; the plan is
registered before its replay."""
import json
import sys
from pathlib import Path

import nfl_sgp as sgp
import nfl_sgp2 as sgp2
import nfl_sgp3 as sgp3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import sgp3_medium_test as smt  # noqa: E402


def _legs(over=0.48, td=(("kc1", "KC", 0.45), ("lv1", "LV", 0.46), ("kc2", "KC", 0.33))):
    tds = [{"gsis_id": g, "name": g, "position": "WR", "team": t, "prob": p, "rookie": False} for g, t, p in td]
    return sgp.game_legs("KC", "LV", p_home=0.8, spread_line=6.5, home_spread_price=1.91, away_spread_price=1.91,
                         total_line=47.5, over_price=1 / over, under_price=1 / (1 - over),
                         home_ml=1.25, away_ml=4.0, td=tds)


def _keys(t):
    return sorted(leg["key"] for leg in t["legs"]) if t["built"] else None


def test_medium_takes_the_picks_team_td_and_the_over():
    legs = _legs(over=0.48)
    v2 = {t["kind"]: t for t in sgp2.build_tickets(legs, "KC", 0.8)}
    v3 = {t["kind"]: t for t in sgp3.build_tickets(legs, "KC", 0.8)}
    assert "TD:lv1" in _keys(v2["medium"]) and "TOTAL:UNDER" in _keys(v2["medium"])
    m = _keys(v3["medium"])
    assert "TOTAL:OVER" in m and not any(k in m for k in ("TD:lv1", "TOTAL:UNDER"))
    assert any(k.startswith("TD:kc") for k in m)
    for kind in ("small", "rookie"):
        assert _keys(v2[kind]) == _keys(v3[kind])
    shadow = sgp3.medium_shadow(list(v2.values()), list(v3.values()))
    assert shadow is v3["medium"] and sgp3.change(v2["medium"], shadow) == "both"
    assert sgp3.shape(shadow) == "TD(own)+WIN+OVER" and sgp3.shape(v2["medium"]) == "TD(other)+WIN+UNDER"


def test_the_under_only_when_it_beats_the_over_by_more_than_under_by():
    for over, side in ((0.5 - sgp3.UNDER_BY / 2 + 0.001, "TOTAL:OVER"), (0.5 - sgp3.UNDER_BY / 2 - 0.001, "TOTAL:UNDER")):
        m = {t["kind"]: t for t in sgp3.build_tickets(_legs(over=over), "KC", 0.8)}["medium"]
        assert side in _keys(m), (over, _keys(m))


def test_no_picks_team_td_means_no_small_and_no_medium_with_why():
    legs = _legs(td=(("lv1", "LV", 0.50), ("lv2", "LV", 0.40)))
    v2 = {t["kind"]: t for t in sgp2.build_tickets(legs, "KC", 0.8)}
    v3 = {t["kind"]: t for t in sgp3.build_tickets(legs, "KC", 0.8)}
    assert v2["small"]["built"] and v2["medium"]["built"]          # v2's fallback: the game's best
    for kind in ("small", "medium"):
        assert not v3[kind]["built"] and v3[kind]["reason"] == sgp3.no_own_td(sgp2.TD_FLOOR)
    assert sgp3.change(v2["medium"], v3["medium"]) == "unbuilt"


def test_same_slip_no_shadow_and_an_unconfident_game_builds_nothing():
    legs = _legs(over=0.60, td=(("kc1", "KC", 0.45), ("kc2", "KC", 0.40)))
    v2, v3 = sgp2.build_tickets(legs, "KC", 0.8), sgp3.build_tickets(legs, "KC", 0.8)
    assert sgp3.medium_shadow(v2, v3) is None
    assert not any(t["built"] for t in sgp3.build_tickets(legs, "KC", 0.6))


def test_the_plan_is_registered_before_the_replay_and_states_what_it_can_detect():
    stored = json.loads(smt.PLAN_FILE.read_text())
    assert stored["sha256"] == smt.plan_sha256()
    assert "Smallest detectable effect" in smt.plan_text()
    if smt.REPLAY_OUT.exists():
        r = json.loads(smt.REPLAY_OUT.read_text())
        assert r["plan_sha256"] == stored["sha256"] and r["plan_registered_at"] == stored["registered_at"]
        assert r["ratio"]["bar"] == r["ratio"]["R"] + smt.Z * r["ratio"]["se"]


def test_pairs_need_both_quotes_before_kickoff_and_one_per_game():
    k = "2026-10-25T20:25:00Z"
    e = lambda i, g, v, d, typed, pair=None: {"id": i, "game_id": g, "kind": "medium", "version": v,  # noqa: E731
                                              "decimal": d, "typed": typed, "kickoff": k, "pair": pair}
    entries = [e("a2", "g1", "sgp-v2", 6.0, "2026-10-24T10:00:00Z"),
               e("a3", "g1", "sgp-v3", 5.0, "2026-10-24T10:01:00Z", "a2"),
               e("b2", "g2", "sgp-v2", 6.0, "2026-10-24T10:00:00Z"),
               e("b3", "g2", "sgp-v3", 5.0, "2026-10-25T21:00:00Z", "b2"),       # after kickoff
               e("c2", "g3", "sgp-v2", None, "2026-10-24T10:00:00Z"),
               e("c3", "g3", "sgp-v3", 5.0, "2026-10-24T10:00:00Z", "c2")]       # v2 not quoted
    assert smt.pairs(entries) == {"g1": (6.0, 5.0)}
    try:
        smt.decide(entries, {"ratio": {"bar": 0.8}})
        raise AssertionError("decided on one pair")
    except SystemExit as x:
        assert "1 of 15" in str(x)
    many = [x for i in range(15) for x in (e(f"{i}2", f"g{i}", "sgp-v2", 6.0, "2026-10-24T10:00:00Z"),
                                            e(f"{i}3", f"g{i}", "sgp-v3", 5.4, "2026-10-24T10:01:00Z", f"{i}2"))]
    assert smt.decide(many, {"ratio": {"bar": 0.8}})["verdict"]["v3_replaces_medium"] is True
    assert smt.decide(many, {"ratio": {"bar": 0.95}})["verdict"]["v3_replaces_medium"] is False


def test_the_third_slot_still_competes_with_another_players_td_as_v2s_does():
    legs = _legs(over=0.48, td=(("kc1", "KC", 0.45), ("lv1", "LV", 0.50)))
    m = {t["kind"]: t for t in sgp3.build_tickets(legs, "KC", 0.8)}["medium"]
    assert _keys(m) == ["TD:kc1", "TD:lv1", "WIN:KC"]


def test_a_logged_shadow_is_graded_with_its_game_and_kept_out_of_v2s_ticket():
    """grade_tickets grades v3's shadow beside v2's MEDIUM (its TD player
    counted as playing from the box score), leaving v2's grade its own."""
    import pandas as pd
    import nfl_predict as npd
    legs = _legs(over=0.48)
    v2 = sgp2.build_tickets(legs, "KC", 0.8)
    for t in v2:
        t["version"] = sgp2.VERSION
    v3 = sgp3.build_tickets(legs, "KC", 0.8)
    med = next(t for t in v2 if t["kind"] == "medium")
    med["shadow_v3"] = dict(sgp3.medium_shadow(v2, v3), version=sgp3.VERSION, shadow=True)
    log = {"picks": {"g": {"home": "KC", "away": "LV", "final": {"home": 31, "away": 24}, "tickets": v2}}}
    box = pd.DataFrame({"game_id": "g", "player_id": ["kc1", "kc2", "lv1"], "rushing_tds": [1.0, 0.0, 0.0],
                        "receiving_tds": [0.0, 0.0, 1.0]})
    assert npd.grade_tickets(log, box) == 1
    m = next(t for t in log["picks"]["g"]["tickets"] if t["kind"] == "medium")
    assert m["result"] in (sgp.WON, sgp.LOST) and m["shadow_v3"]["result"] == sgp.WON   # kc1 scored, KC won, 55 > 47.5
    assert set(m["shadow_v3"]["leg_results"]) == {leg["key"] for leg in m["shadow_v3"]["legs"]}
