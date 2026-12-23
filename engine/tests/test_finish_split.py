"""D1-12: the split under the finish bar (KO or submission, if it ends
early) is the method estimator's when the bout's legs were estimated, else
the model's own, and says which."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import app_export as ax  # noqa: E402
import grade  # noqa: E402

APP = ENGINE.parent / "app"
MODEL = {"KO/TKO": 0.30, "Submission": 0.10, "Decision": 0.60}


def legs(ko_red=0.20, sub_red=0.05, ko_blue=0.10, sub_blue=0.05, reason=None):
    out = []
    for corner, ko, sub in (("red", ko_red, sub_red), ("blue", ko_blue, sub_blue)):
        for t, c in (("KO/TKO", ko), ("Submission", sub), ("Decision", 0.3)):
            out.append({"corner": corner, "type": t, "market_chance": None if reason else c,
                        "missing_reason": reason})
    return out


def test_the_estimators_split_when_the_legs_were_estimated():
    s = ax.finish_split_payload({"method_legs": legs(), "method_probs": MODEL})
    assert s["ko"] == pytest.approx(0.30 / 0.40)
    assert s["source"] == "market-trained estimate" and s["note"] is None


def test_the_models_split_when_they_were_not_and_why():
    why = "No moneyline pair on file for this fight: the estimate is built from the market's no-vig chance."
    s = ax.finish_split_payload({"method_legs": legs(reason=why), "method_probs": MODEL})
    assert s["ko"] == pytest.approx(0.75) and s["source"] == "the model's own split" and s["note"] == why
    s = ax.finish_split_payload({"method_probs": MODEL})
    assert s["source"] == "the model's own split" and s["note"]
    assert ax.finish_split_payload({"method_legs": legs(reason=why)}) is None
    assert ax.finish_split_payload({}) is None


def test_a_real_estimate_gives_a_split():
    est = ax.method_estimator()
    if est["model"] is None:
        pytest.skip(est["missing"])
    import pandas as pd
    archive = pd.DataFrame([("Alpha One", "Beta Two", "2026-01-10", "Alpha One", "KO/TKO")],
                           columns=["r_name", "b_name", "date", "winner", "method"])
    fight = {"number": 1, "red": "Alpha One", "blue": "Beta Two", "pick": "Alpha One",
             "win_prob": 0.66, "market_prob": 0.62, "rounds_scheduled": 3, "method_probs": MODEL}
    fight["method_legs"] = ax.method_legs_payload(fight, "lightweight", archive, "2026-11-14", est)
    s = ax.finish_split_payload(fight)
    assert s["source"] == "market-trained estimate" and 0.0 < s["ko"] < 1.0


def test_it_ships_because_its_registered_test_passed():
    result = json.loads((ENGINE / "experiments" / "finish_split_test.json").read_text())
    assert result["verdict"] == "PASS" and result["hi"] < 0
    assert "finish_split_payload(_card_fight)" in (ENGINE / "predict_card.py").read_text()


def test_the_logged_pick_keeps_the_split_it_showed():
    history = {"predictions": [{"fight_id": "2027-01-09_A_B", "timestamp": "2027-01-08T00:00:00"}]}
    split = {"ko": 0.7, "source": "market-trained estimate", "note": None}
    assert grade.attach_shown(history, "2027-01-09", [{"red": "A", "blue": "B", "finish_split": split}]) == 1
    assert history["predictions"][0]["shown"]["finish_split"] == split


def _finish_split_js():
    text = (APP / "app.js").read_text()
    m = re.search(r"^function finishSplit\(f\) \{.*?^\}\n", text, re.S | re.M)
    assert m, "app.js defines finishSplit"
    return m.group(0)


def test_the_bout_panel_reads_the_split_and_names_it():
    text = (APP / "app.js").read_text()
    body = text[text.index("function boutRow(f, i) {"):]
    assert "finishSplit(f)" in body and "split.label" in body
    assert 'mp["KO/TKO"] / (mp["KO/TKO"] + mp.Submission)' not in body, "the split is read in one place"


def test_the_app_helper_prefers_the_engines_field():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    script = _finish_split_js() + """
const out = [
  finishSplit({finish_split: {ko: 0.7, source: "market-trained estimate"}, method_probs: %s}),
  finishSplit({method_probs: %s}),
  finishSplit({finish_split: null}),
];
console.log(JSON.stringify(out));
""" % (json.dumps(MODEL), json.dumps(MODEL))
    out = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    assert out[0] == {"share": 0.7, "label": "market-trained estimate"}
    assert out[1]["share"] == pytest.approx(0.75) and out[1]["label"] == "the model's own split"
    assert out[2] is None
