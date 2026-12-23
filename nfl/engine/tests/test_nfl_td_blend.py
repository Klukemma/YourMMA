"""C1-05 with B1-01 (nfl_td_blend.py): the one TD blend the tickets rank on
once B1-01's test passes - and a no-op until then."""
import json
import math

import nfl_td_blend as tb

KICK = "2026-12-27T18:00:00Z"
PRICES = {"a": {"implied": 0.40, "as_of": "2026-12-27T10:00:00Z"},     # 8 h before: in the window
          "b": {"implied": 0.30, "as_of": "2026-12-24T10:00:00Z"},     # 80 h before: out of it
          "c": {"implied": None, "as_of": None}}
CANDS = [{"gsis_id": "a", "prob": 0.30}, {"gsis_id": "b", "prob": 0.25}, {"gsis_id": "c", "prob": 0.20},
         {"gsis_id": "d", "prob": 0.10}]


def test_until_b1_01_passes_nothing_moves(tmp_path):
    assert tb.fit(result=tmp_path / "none.json") is None
    (tmp_path / "r.json").write_text(json.dumps({"ships": False}))
    assert tb.fit(result=tmp_path / "r.json", fit_file=tmp_path / "f.json") is None
    if not (tb.RESULT.exists() and json.loads(tb.RESULT.read_text()).get("ships")):
        assert tb.fit() is None
        assert tb.blend_candidates(CANDS, PRICES, KICK) is CANDS


def test_a_shipped_fit_blends_only_priced_candidates_in_the_window_and_keeps_ours(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps({"ships": True}))
    (tmp_path / "f.json").write_text(json.dumps({"mix": [0.1, 0.5, 0.6]}))
    mix = tb.fit(result=tmp_path / "r.json", fit_file=tmp_path / "f.json")
    out = {c["gsis_id"]: c for c in tb.blend_candidates(CANDS, PRICES, KICK, mix=mix)}
    lg = lambda p: math.log(p / (1 - p))  # noqa: E731
    want = 1 / (1 + math.exp(-(0.1 + 0.5 * lg(0.30) + 0.6 * lg(0.40))))
    assert out["a"]["blended"] and abs(out["a"]["prob"] - want) < 1e-12 and out["a"]["p_model"] == 0.30
    for k in ("b", "c", "d"):
        assert not out[k]["blended"] and out[k]["prob"] == out[k]["p_model"]


def test_the_window_is_b1_01s():
    assert tb.in_window("2026-12-26T07:00:00Z", KICK) and not tb.in_window("2026-12-26T05:00:00Z", KICK)
    assert not tb.in_window("2026-12-27T18:00:00Z", KICK) and not tb.in_window(None, KICK)
