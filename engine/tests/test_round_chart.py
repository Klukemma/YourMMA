"""D1-11: the round chart agrees with the finish bar, ships because its
registered test passed, and the simulation caveat reads its numbers."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

import app_export as ax  # noqa: E402
import round_chart as rc  # noqa: E402

APP = ENGINE.parent / "app"


def _splits():
    rng = np.random.default_rng(0)
    s = rng.uniform(0.2, 0.8, 400)
    rounds = rng.integers(1, 4, 400)
    k = np.where(np.arange(400) % 5 == 0, 5, 3)
    rounds = np.where(k == 5, rng.integers(1, 6, 400), rounds)
    method = np.where(np.arange(400) % 3 == 0, "Decision", "KO/TKO")
    return rc.fit_splits(s, rounds, k, method)


@pytest.mark.parametrize("k", [3, 5])
def test_the_chart_sums_to_the_finish_bar(k):
    c = rc.chart(0.62, 0.55, k, _splits())
    assert len(c["by_round"]) == k
    assert sum(c["by_round"]) == pytest.approx(0.62) and c["distance"] == pytest.approx(0.38)


def test_no_student_no_chart():
    assert rc.chart(0.62, None, 3, _splits()) is None
    assert rc.chart(0.62, 0.5, 3, None) is None


def test_too_few_finishes_fall_back_to_pooled_shares():
    split = rc.split_model([0.1, 0.2], [0, 1], 3)
    assert np.allclose(split([0.5])[0], [0.5, 0.5, 0.0])


def test_the_payload_keeps_a_whole_chart_only():
    assert ax.round_chart_payload({"by_round": [0.2, 0.1, 0.05], "distance": 0.65, "source": "x"})["distance"] == 0.65
    assert ax.round_chart_payload({"by_round": [0.2, float("nan")], "distance": 0.7}) is None
    assert ax.round_chart_payload(None) is None


def test_it_ships_because_its_registered_test_passed():
    r = json.loads((ENGINE / "experiments" / "round_chart_test.json").read_text())
    assert r["verdict"] == "PASS" and r["hi"] < 0
    src = (ENGINE / "predict_card.py").read_text()
    assert "'round_chart': _round_chart.chart(" in src and "'round_chart': _pred.get('round_chart')" in src


def test_the_simulation_caveat_reads_its_numbers():
    text = ax.simulation_caveat({"simulator": {"bouts": 4294, "finish_share_simulated": 0.521,
                                               "finish_share_actual": 0.495}, "by_year": {"2016": 0}})
    assert "4,294 bouts since 2016" in text and "52%" in text and "50%" in text and "firmer" in text
    assert "not measured" in ax.simulation_caveat({"simulator": None})
    assert not re.search(r"0\.559|55% of fights", ax.SIMULATION_CAVEAT)


def test_the_app_draws_it_beside_the_bar_and_drops_the_simulations():
    text = (APP / "app.js").read_text()
    body = text[text.index("function boutRow(f, i) {"):]
    assert "${roundChartHtml(f)}" in body and "rounds && !f.round_chart" in body


def test_the_app_helper_renders_the_rounds_and_the_distance():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    text = (APP / "app.js").read_text()
    fn = re.search(r"^function roundChartHtml\(f\) \{.*?^\}\n", text, re.S | re.M).group(0)
    script = ("const pct = (v) => Math.round(v * 100) + '%'; const esc = (s) => String(s);\n" + fn +
              "console.log(JSON.stringify([roundChartHtml({round_chart: {by_round: [0.3, 0.2, 0.1], distance: 0.4, "
              "source: 'the finish bar, split by round'}}), roundChartHtml({})]));")
    out = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    assert "R1 30% · R2 20% · R3 10% · distance 40%" in out[0] and out[1] == ""
