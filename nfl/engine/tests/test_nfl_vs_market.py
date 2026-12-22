"""G1-16: the NFL record beside the market's own on the same games."""
import json

import nfl_data as nd
import nfl_export as nx


def _pick(gid, week, home_prob, market_prob, home_won):
    pick = "KC" if home_prob >= 0.5 else "LV"
    return gid, {"game_id": gid, "season": 2026, "week": week, "home": "KC", "away": "LV", "pick": pick,
                 "pick_prob": max(home_prob, 1 - home_prob), "home_prob": home_prob, "market_prob": market_prob,
                 "correct": (pick == "KC") == home_won}


def test_the_market_line_is_the_same_games_and_its_counts_match_the_record():
    log = {"picks": dict([_pick("a", 1, 0.7, 0.66, True), _pick("b", 1, 0.45, 0.55, True),
                          _pick("c", 2, 0.6, None, False), _pick("d", 2, 0.3, 0.35, False)])}
    log["picks"]["e"] = dict(_pick("e", 3, 0.6, 0.6, True)[1], correct=None)     # not graded yet
    t = nx.track_record(log)
    v = t["vs_market"]
    assert (v["all"]["games"], v["all"]["right"]) == (t["graded"], t["correct"]) == (4, 2)
    assert v["priced"] == 3 and v["ours"]["games"] == v["market"]["games"] == 3
    assert v["ours"]["right"] == 2 and v["market"]["right"] == 3     # b: ours LV at 0.45, the market KC at 0.55


def test_on_the_committed_log_the_counts_are_the_track_records():
    log = json.loads((nd.DATA / "prediction_history.json").read_text())
    t = nx.track_record(log)
    v = t["vs_market"]
    assert (v["all"]["games"], v["all"]["right"]) == (t["graded"], t["correct"])
    assert abs(v["ours"]["log_loss"] - t["log_loss"]) < 1e-9 or v["priced"] < t["graded"]
