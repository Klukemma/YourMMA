"""Touchdown picks against the books' anytime-TD price (nfl_export.td_vs_books):
only picks with a chance and a price seen before kickoff, who played, in
graded games; the whole list where it was logged and graded, else the top
three; the flat-stake return and its game-resampled interval."""

import pytest

import nfl_export as nx

KICK = "2026-12-06T18:00:00Z"


def _price(american, decimal, seen="2026-12-05T12:00:00Z"):
    return {"american": american, "decimal": decimal, "implied": 1 / decimal, "as_of": seen,
            "missing": None, "est": True}


def _t(gsis, prob, decimal, scored, seen="2026-12-05T12:00:00Z", **kw):
    return dict({"gsis_id": gsis, "name": gsis.upper(), "prob": prob,
                 "price": _price(100, decimal, seen), "scored": scored}, **kw)


def _log():
    top_home = [_t("a", 0.45, 2.0, True), _t("b", 0.30, 3.0, False),
                _t("c", 0.25, 4.0, None)]                                   # did not play: void
    all_home = top_home + [_t("d", 0.10, 6.0, True),
                           _t("e", None, 8.0, False),                       # no chance: dash
                           _t("f", 0.12, 5.0, False, seen="2026-12-06T18:30:00Z")]   # price after kickoff
    away = [_t("v", 0.40, 2.2, False), dict(_t("w", 0.20, 4.0, True), price={"american": None,
                                                                             "missing": "no price"})]
    return {"schema": 1, "picks": {
        "2026_14_LV_KC": {"season": 2026, "week": 14, "kickoff": KICK, "home": "KC", "away": "LV",
                          "td_graded": True, "td_all_graded": True,
                          "home_td": top_home, "home_td_all": all_home, "away_td": away},
        "2026_14_NYJ_BUF": {"season": 2026, "week": 14, "kickoff": KICK, "home": "BUF", "away": "NYJ",
                            "td_graded": True, "home_td": [_t("x", 0.50, 1.8, True)]},
        "2026_15_DEN_LAC": {"season": 2026, "week": 15, "kickoff": "2026-12-13T21:00:00Z",
                            "home": "LAC", "away": "DEN",                     # not graded yet
                            "home_td": [_t("y", 0.5, 2.0, None)]},
    }}


def test_only_picks_with_a_chance_a_pre_game_price_and_a_result_count():
    rows = nx.td_vs_books_rows(_log())
    got = sorted(zip(rows["game_id"], rows["top3"], rows["decimal"]))
    assert got == sorted([("2026_14_LV_KC", True, 2.0), ("2026_14_LV_KC", True, 3.0),
                          ("2026_14_LV_KC", False, 6.0), ("2026_14_LV_KC", True, 2.2),
                          ("2026_14_NYJ_BUF", True, 1.8)])


def test_the_groups_numbers_and_the_flat_stake_return():
    out = nx.td_vs_books(_log(), draws=500)
    top = out["groups"]["top3"]
    # a +1.0, b -1, v -1, x +0.8
    assert top["n"] == 4 and top["games"] == 2 and top["scored"] == 2
    assert top["roi"] == pytest.approx((1.0 - 1 - 1 + 0.8) / 4)
    assert top["ours"] == pytest.approx((0.45 + 0.30 + 0.40 + 0.50) / 4)
    assert top["books"] == pytest.approx((1 / 2.0 + 1 / 3.0 + 1 / 2.2 + 1 / 1.8) / 4)
    assert top["roi_low"] <= top["roi"] <= top["roi_high"]
    every = out["groups"]["all"]
    assert every["n"] == 5 and every["roi"] == pytest.approx((1.0 - 1 + 5.0 - 1 + 0.8) / 5)
    above = out["groups"]["above_book"]                    # prob > 1/decimal: d (0.10 < 0.167) no
    assert above["n"] == sum(1 for p, d in ((0.45, 2.0), (0.30, 3.0), (0.10, 6.0), (0.40, 2.2), (0.50, 1.8))
                             if p > 1 / d)
    assert out["weeks"] == [{"season": 2026, "week": 14}]
    assert out["definition"] == nx.TD_VS_BOOKS_DEFINITION


def test_one_game_has_no_interval_and_an_empty_log_counts_nothing():
    log = _log()
    del log["picks"]["2026_14_NYJ_BUF"]
    top = nx.td_vs_books(log)["groups"]["top3"]
    assert top["games"] == 1 and top["roi_low"] is None and top["roi_high"] is None
    empty = nx.td_vs_books({"picks": {}})
    assert all(g == {"n": 0, "games": 0} for g in empty["groups"].values()) and empty["weeks"] == []


def test_the_interval_is_the_same_every_run():
    a = nx.td_vs_books(_log())["groups"]["all"]
    b = nx.td_vs_books(_log())["groups"]["all"]
    assert (a["roi_low"], a["roi_high"]) == (b["roi_low"], b["roi_high"])
