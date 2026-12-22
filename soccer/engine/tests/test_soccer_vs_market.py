"""G1-16: each soccer record beside the market's own on the same matches."""
import soccer_predict as sp


def _p(mid, league, basis, probs, market, result, kickoff="2026-12-19T15:00:00Z", void=None):
    pick = max(probs, key=probs.get)
    return mid, {"match_id": mid, "league": league, "group": "top", "basis": basis, "kickoff": kickoff,
                 "p_h": probs["H"], "p_d": probs["D"], "p_a": probs["A"], "pick": pick, "void": void,
                 "market": None if market is None else {"p_h": market["H"], "p_d": market["D"], "p_a": market["A"]},
                 "final": {"result": result, "home": 1, "away": 0}, "correct": pick == result}


def test_a_market_priced_pick_is_left_out_and_counted_and_each_league_is_its_own():
    even = {"H": 0.45, "D": 0.28, "A": 0.27}
    log = {"picks": dict([
        _p("1", "E0", "recalibrated", {"H": 0.5, "D": 0.3, "A": 0.2}, {"H": 0.48, "D": 0.29, "A": 0.23}, "H"),
        _p("2", "E0", "raw", even, even, "A"),                                   # the market's own price
        _p("3", "SP1", "model", {"H": 0.4, "D": 0.3, "A": 0.3}, None, "H"),     # no price logged
        _p("4", "SP1", "model", {"H": 0.3, "D": 0.3, "A": 0.4}, {"H": 0.5, "D": 0.25, "A": 0.25}, "H",
           kickoff="2026-12-12T15:00:00Z"),
        _p("5", "SP1", "model", {"H": 0.3, "D": 0.3, "A": 0.4}, None, "H", void="postponed"),
    ])}
    rec = sp.live_record(log)
    v = rec["vs_market"]
    assert v["market_own"] == 1 and v["all"]["games"] == 3 and v["priced"] == 2
    assert v["ours"]["right"] == 1 and v["market"]["right"] == 2 and v["diff"]["groups"] == 2
    e0, sp1 = rec["by_league"]["E0"]["vs_market"], rec["by_league"]["SP1"]["vs_market"]
    assert (e0["market_own"], e0["priced"], e0["all"]["games"]) == (1, 1, 1)
    assert (sp1["market_own"], sp1["priced"], sp1["all"]["games"]) == (0, 1, 2)
    assert v["small"] is True and rec["by_group"]["top"]["vs_market"]["priced"] == 2
