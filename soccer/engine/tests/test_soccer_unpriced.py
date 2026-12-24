"""A match with no price yet: the chances read off both clubs' recent prices
(soccer_unpriced, after experiments/price_ratings_test.py) - applied only to
the model alone's rows of the leagues the test shipped to, read entirely from
its result file, and printed by the app from the data."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import soccer_unpriced as sun

APP = Path(__file__).resolve().parents[2] / "app" / "app.js"


def _result(verdict="PASS", ships=None):
    return {"verdict": verdict, "rows": 106188, "ships": ships if ships is not None else {"E0": True, "SP1": False},
            "chosen": {"k": 0.35, "shrink": 0.2, "blend": True, "rest": False},
            "log_loss": {"candidate": 1.00782, "model": 1.01611, "base": 1.07426},
            "pooled": {"n": 106188, "mean": -0.00829, "lo": -0.00896, "hi": -0.00751},
            "by_group": {"top five": {"n": 17937, "mean": -0.00536, "lo": -0.00702, "hi": -0.00366}},
            "market_rows": {"rows": 106099, "market": 1.00254, "candidate": 1.00802, "model": 1.01632},
            "by_league": {"E0": {"group": "top five", "confirm": {"n": 3800, "candidate": 0.9554}}}}


def _frame():
    frame = pd.DataFrame({"league": ["E0", "E0", "SP1", "E0"], "match_id": list("abcd"),
                          "date": pd.to_datetime(["2026-12-26"] * 4)}, index=[5, 6, 7, 8])
    blended = pd.DataFrame({"p_h": [0.5, 0.4, 0.3, 0.2], "p_d": [0.3] * 4, "p_a": [0.2, 0.3, 0.4, 0.5],
                            "basis": ["model", "recalibrated", "model", "model"]}, index=frame.index)
    return frame, blended


def test_only_the_model_alones_rows_of_a_shipped_league_with_a_chance_are_read_off_recent_prices(tmp_path, monkeypatch):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(_result()))
    frame, blended = _frame()
    cand = np.array([[0.6, 0.25, 0.15], [0.1, 0.2, 0.7], [0.3, 0.3, 0.4], [np.nan] * 3])
    seen = {}

    def walk(f, k, shrink):
        seen["walk"] = (k, shrink)
        return "w"

    def chances(f, w, preds, blend, rest, warm=None):
        seen["chances"] = (blend, rest)
        return cand, {"2026-07-01": [1.0], "2027-01-01": [1.0]}
    monkeypatch.setattr(sun.spr, "walk", walk)
    monkeypatch.setattr(sun.spr, "chances", chances)
    monkeypatch.setattr(sun.spr, "first_seasons", lambda f: np.zeros(len(f), bool))
    out, info = sun.apply(frame, None, blended, path=path, log=lambda *a: None)
    assert seen == {"walk": (0.35, 0.2), "chances": (True, False)}            # the chosen combination, from the file
    assert list(out["basis"]) == ["ratings", "recalibrated", "model", "model"]  # a priced row; a league not shipped; no chance
    assert out.loc[5, ["p_h", "p_d", "p_a"]].tolist() == [0.6, 0.25, 0.15]
    assert out.loc[7, "p_h"] == 0.3 and out.loc[8, "p_h"] == 0.2
    assert info == {"applied": 1, "leagues": ["E0"], "refit": "2026-07-01"}
    assert list(blended["basis"]) == ["model", "recalibrated", "model", "model"]   # the caller's frame is untouched


@pytest.mark.parametrize("content", [None, "not json", json.dumps(_result(verdict="FAIL"))])
def test_without_a_passed_result_nothing_changes(tmp_path, content):
    path = tmp_path / "r.json"
    if content is not None:
        path.write_text(content)
    frame, blended = _frame()
    out, info = sun.apply(frame, None, blended, path=path, log=lambda *a: None)
    assert out is blended and info["applied"] == 0


def test_the_record_and_each_leagues_backtest_come_from_the_result():
    r = _result()
    rec = sun.record(r)
    assert rec["verdict"] == "PASS" and rec["leagues"] == ["E0"] and rec["pooled"]["hi"] == -0.00751
    assert rec["test"].endswith("price_ratings_test.py")
    assert sun.backtest_of("E0", r) == (0.9554, 3800) and sun.backtest_of("SP1", r) == (None, 0)
    assert sun.record({}) == {"missing_reason": "the test has not been run"} or sun.record({})["verdict"] is None


def _node(expr, data):
    js = APP.read_text()
    body = js[js.index("// No price yet: begin"):js.index("// No price yet: end")]
    harness = """
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const num = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d));
""" + body + """
const d = %s;
process.stdout.write(%s);
""" % (json.dumps(data), expr)
    out = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_the_method_card_prints_the_tests_numbers_from_the_data_and_says_which_pick_a_match_without_a_price_gets():
    d = {"unpriced": dict(sun.record(_result()), test="soccer/engine/experiments/price_ratings_test.py")}
    card = _node("unpricedCard(d)", d)
    for got in ("No price yet", "106,188 matches", "1.0078", "1.0161", "1.0743", "1.0025", "106,099",
                "-0.0083", "-0.0090 to -0.0075", "-0.0054", "17,937", "price_ratings_test.py",
                "both clubs&#39; earlier matches" if "&#39;" in card else "both clubs' earlier matches"):
        assert got in card, got
    assert _node("String(unpricedShips(d))", d) == "true"
    d["unpriced"]["verdict"] = "FAIL"
    assert "keeps the model alone" in _node("unpricedCard(d)", d) and _node("String(unpricedShips(d))", d) == "false"
    assert _node("unpricedCard({})", {}) == ""
