"""history.json (N2-01): past cards, per-team records, the split sentence
and the model's score miss."""
import json

import nfl_export as nx


def _pick(gid, season, week, home, away, final, **kw):
    p = {"game_id": gid, "season": season, "week": week, "home": home, "away": away,
         "kickoff": f"2026-10-{week:02d}T17:00:00Z", "pick": home, "pick_prob": 0.6, "tier": "LEAN",
         "model_spread": 3.0, "model_total": 45.0, "market_spread": 2.5, "market_total": 44.5,
         "final": final}
    p.update(kw)
    return p


LOG = {"picks": {
    "a": _pick("a", 2026, 6, "LA", "ARI", {"home": 24, "away": 20}, correct=True, total_correct=False,
               spread_correct=True, total_pick={"side": "OVER", "line": 44.5}),
    "b": _pick("b", 2026, 6, "LV", "STL", {"home": 17, "away": 20}, correct=False, total_correct=None,
               spread_correct=False, total_pick={"side": "UNDER", "line": 37.0}, market_total=37.0),
    "c": _pick("c", 2026, 7, "LA", "SF", None),
    "v": _pick("v", 2026, 7, "KC", "DEN", {"home": 20, "away": 20}, correct=None, void=True),
}}

SPLIT = {"halves": {"A": [2016, 2020], "B": [2021, 2025]}, "plan_registered_at": "2026-12-22T16:46:00Z",
         "kinds": {k: {"word": "did not repeat", "r": 0.1, "lo": -0.25, "hi": 0.42,
                       "by_team": {"LA": {"A": [40, 80], "B": [45, 85]}}} for k in ("total", "winner", "spread")}}


def test_the_model_score_reads_its_margin_and_total_as_two_scores():
    assert nx.model_score(3.0, 45.0) == {"home": 24.0, "away": 21.0}
    assert nx.model_score(None, 45.0) is None and nx.model_score(3.0, None) is None


def test_past_cards_are_weeks_newest_first_with_each_call_counted_and_a_void_left_out():
    weeks = nx.past_cards(LOG)
    assert [(w["week"], len(w["games"])) for w in weeks] == [(7, 1), (6, 2)]
    w6 = weeks[1]
    assert w6["winner"] == [1, 2] and w6["total"] == [0, 1] and w6["spread"] == [1, 2]
    assert w6["games"][0]["model_score"] == {"home": 24.0, "away": 21.0}
    assert weeks[0]["winner"] == [0, 0] and weeks[0]["games"][0]["final"] is None


def test_team_records_count_both_sides_under_the_current_code_with_the_backtest_beside():
    t = nx.team_records(LOG, SPLIT)
    # STL is LA's old code: game b (STL at LV) counts for LA, never under STL.
    assert "STL" not in t
    assert t["LA"]["live"]["winner"] == [1, 2] and t["LA"]["live"]["spread"] == [1, 2]
    assert t["LA"]["live"]["total"] == [0, 1]                        # b's total was a push
    assert t["LA"]["live"]["over_under_push"] == [0, 1, 1]           # 44 under 44.5; 37 on 37
    assert t["LV"]["live"]["over_under_push"] == [0, 0, 1] and "backtest" not in t["LV"]
    assert t["LA"]["backtest"] == {"total": [85, 165], "winner": [85, 165], "spread": [85, 165]}


def test_the_split_sentence_is_built_from_the_result_files_words():
    s = nx.split_sentence(SPLIT)
    assert s.startswith("A team's record in 2016-2020 did not predict its record in 2021-2025 on totals, winners or the spread")
    assert "registered test N2-01" in s and "history, not as a reason" in s
    mixed = json.loads(json.dumps(SPLIT))
    mixed["kinds"]["total"]["word"] = "repeated"
    m = nx.split_sentence(mixed)
    assert "predicted its record in 2021-2025 on totals, not on winners or the spread" in m
    assert "still no edge" in m
    assert nx.split_sentence({}) is None


def test_the_payload_says_why_when_the_split_file_is_missing(tmp_path):
    h = nx.history_payload(LOG, tmp_path / "none.json")
    assert h["split"] == {"missing_reason": "the per-team test (N2-01) has no result file"}
    assert h["score_miss"]["games"] == 2 and h["score_miss"]["model_total"] == (abs(45 - 44) + abs(45 - 37)) / 2
    assert nx.score_miss({"picks": {}}) == {"games": 0, "missing_reason": "no graded game with the model's score yet"}


def test_the_shipped_split_sentence_matches_the_registered_result():
    shipped = json.loads(nx.TEAM_SPLIT.read_text())
    s = nx.split_sentence(shipped)
    words = {v["word"] for v in shipped["kinds"].values()}
    assert ("did not predict" in s) == (words == {"did not repeat"})


def test_the_backtest_years_come_from_the_split_files_halves(tmp_path):
    real = nx.history_payload({"picks": {}}, nx.TEAM_SPLIT)
    halves = json.loads(nx.TEAM_SPLIT.read_text())["halves"]
    assert real["backtest_years"] == [halves["A"][0], halves["B"][1]]
    assert f"{halves['A'][0]}-{halves['B'][1]}" in real["basis"]
    assert nx.history_payload({"picks": {}}, tmp_path / "none.json")["backtest_years"] is None


def test_past_cards_grade_the_market_and_the_model_alone_and_the_score_miss():
    import nfl_export as nx
    pick = {"season": 2026, "week": 7, "game_type": "REG", "game_id": "g1", "away": "LV", "home": "KC",
            "kickoff": "2026-10-25T17:00:00Z", "pick": "KC", "pick_prob": 0.8, "correct": False,
            "model_prob": 0.45, "market_prob": 0.78, "model_spread": 7.0, "model_total": 45.0,
            "final": {"home": 17, "away": 24}}
    (w,) = nx.past_cards({"picks": {"g1": pick}})
    (c,) = w["games"]
    # The market favoured KC and lost; the model alone picked LV and won.
    assert c["market_pick"] == "KC" and c["market_correct"] is False and abs(c["market_pick_prob"] - 0.78) < 1e-9
    assert c["model_pick"] == "LV" and c["model_correct"] is True
    assert c["score_off"] == {"total": 4.0, "margin": 14.0}
    assert w["market_winner"] == [0, 1] and w["same_as_market"] == [1, 1]
    assert w["model_vs_market"] == {"games": 1, "graded": 1, "model_right": 1, "market_right": 0}
    assert w["score_off"] == {"games": 1, "total": 4.0, "margin": 14.0}
    # No price: no market pick, said, never a guess.
    (w2,) = nx.past_cards({"picks": {"g1": dict(pick, market_prob=None)}})
    assert w2["games"][0]["market_pick"] is None and w2["market_winner"] == [0, 0]
    # Each team's record carries the market favourite's beside ours.
    teams = nx.team_records({"picks": {"g1": pick}})
    assert teams["KC"]["live"]["market_winner"] == [0, 1] and teams["KC"]["live"]["winner"] == [0, 1]
