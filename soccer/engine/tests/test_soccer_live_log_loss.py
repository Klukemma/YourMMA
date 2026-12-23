"""E1-16: the live log loss by how the pick was made x league group, beside
the backtest's for the same leagues - on a made-up log, against a count
made here another way; and the Record tab's card, rendered in node from
app.js's own function, shows no value in a cell under the minimum and
every number it shows with its count."""
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import soccer_leagues as slg
import soccer_predict as sp

APP = Path(__file__).resolve().parents[2] / "app" / "app.js"


def _pick(i, league, basis, res, p, **kw):
    q = {"H": p, "D": (1 - p) / 2, "A": (1 - p) / 2}
    return {"match_id": f"{league}-{i}", "league": league, "basis": basis, "p_h": q["H"], "p_d": q["D"], "p_a": q["A"],
            "kickoff": "2026-12-19T15:00:00Z", "pick": "H", "final": {"result": res}, "correct": res == "H", **kw}


def _log():
    rng = np.random.default_rng(7)
    picks = {}
    for i in range(150):                                    # recalibrated, top five: E0 and SP1
        lg = "E0" if i % 3 else "SP1"
        picks[f"a{i}"] = _pick(i, lg, "recalibrated", rng.choice(["H", "D", "A"]), float(rng.uniform(0.3, 0.7)))
    for i in range(40):                                     # model alone, other European: too few
        picks[f"b{i}"] = _pick(i, "E2", "model", rng.choice(["H", "D", "A"]), 0.45)
    picks["void"] = _pick(0, "E0", "recalibrated", "H", 0.01, void="logged after kickoff")
    picks["pending"] = _pick(1, "E0", "recalibrated", None, 0.5, correct=None, final=None)
    picks["before"] = _pick(2, "E0", None, "H", 0.5)
    picks["prov"] = _pick(3, "ARG", "raw", "D", 0.4, final={"result": "D", "provisional": True}, correct=False)
    return {"picks": picks}


def test_each_cell_is_its_own_picks_and_the_backtest_is_the_same_leagues_weighted_as_live():
    g = sp.live_log_loss(_log())
    cells = {(c["basis"], c["group"]): c for c in g["cells"]}
    assert set(cells) == {("recalibrated", "top"), ("model", "europe"), ("raw", "extra")}
    assert g["no_basis"] == 1 and g["min"] == 100
    # counted again here, the long way
    picks = [p for k, p in _log()["picks"].items() if k.startswith("a")]
    losses = [-math.log({"H": p["p_h"], "D": p["p_d"], "A": p["p_a"]}[p["final"]["result"]]) for p in picks]
    top = cells[("recalibrated", "top")]
    assert top["n"] == 150 and top["log_loss"] == pytest.approx(sum(losses) / 150, abs=1e-12)
    assert top["se"] == pytest.approx(float(np.std(losses, ddof=1)) / math.sqrt(150))
    assert top["hi"] - top["lo"] == pytest.approx(4 * top["se"])
    n_e0 = sum(1 for p in picks if p["league"] == "E0")
    conf = {c: slg.SHIPPED[c]["measured"]["confirm"] for c in ("E0", "SP1")}
    want = (n_e0 * conf["E0"]["pick_recalibrated"] + (150 - n_e0) * conf["SP1"]["pick_recalibrated"]) / 150
    assert top["backtest"] == pytest.approx(want)
    assert top["backtest_matches"] == conf["E0"]["matches"] + conf["SP1"]["matches"]
    assert cells[("model", "europe")]["backtest"] == slg.SHIPPED["E2"]["measured"]["confirm"]["model"]
    arg = cells[("raw", "extra")]
    assert arg["provisional"] == 1 and arg["closing_picks"] == 1 and arg["se"] is None
    assert arg["backtest"] == slg.SHIPPED["ARG"]["measured"]["confirm"]["market"]


def _render(grid, groups, league="null"):
    js = APP.read_text()
    body = js[js.index("const LL_BASIS"):js.index("// The Record tab for the picker's choice")]
    harness = """
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const num = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d));
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const GROUP_PROSE = { top: "the top five", europe: "the other European divisions", extra: "the extra leagues" };
const DESK = { cardFold: (t, s, b) => `<h2>${t}</h2><p>${s}</p>${b}` };
""" + body + """
const w = { groups: { top: { name: "Top five" }, europe: { name: "Other European" }, extra: { name: "Extra" } },
            group: { E0: "top", E2: "europe" } };
process.stdout.write(logLossCard(%s, %s, w, %s));
""" % (json.dumps(grid), json.dumps(groups), league)
    out = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_the_card_shows_no_value_under_the_minimum_and_every_value_with_its_count():
    grid = sp.live_log_loss(_log())
    html = _render(grid, ["top", "europe", "extra"])
    cells = {(c["basis"], c["group"]): c for c in grid["cells"]}
    top = cells[("recalibrated", "top")]
    assert f"{top['log_loss']:.3f}" in html and f"±{2 * top['se']:.3f}" in html and "150 picks" in html
    assert f"{top['backtest']:.3f}" in html and f"{top['backtest_matches']:,} matches" in html
    assert "too few yet (40)" in html and "too few yet (1)" in html
    e2 = cells[("model", "europe")]
    rows = re.findall(r"<tr><td>Model alone[^<]*</td>(.*?)</tr>", html)
    assert len(rows) == 1 and f"{e2['log_loss']:.3f}" not in rows[0].split("</td>")[0]
    assert "1 settled pick\n" in html or "1 settled pick " in html          # the no-basis count, from the file
    assert "closing prices" in html
    one = _render(grid, ["europe"], '"E2"')
    assert "not over the league alone" in one and "Top five" not in one
    assert _render({"min": 100, "cells": [], "no_basis": 0}, ["top"]) == ""


def test_the_live_record_carries_the_grid():
    assert sp.live_record(_log())["log_loss_grid"] == sp.live_log_loss(_log())
