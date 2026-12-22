"""F1-18's run-once code, on made-up rows (the real result is the test's own
file): the band baseline, the rule and the Record tab's sentence."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import pick_drift_test as pdt  # noqa: E402


def _table(shift, n=2400, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for g in pdt.GROUPS:
        for h in pdt.HALVES:
            for i in range(n):
                q = rng.uniform(0.1, 0.8)
                for k, s in enumerate(pdt.SIDES):
                    picked = k == 0
                    drift = rng.normal(0, 0.01) + (shift if picked else 0)
                    rows.append({"match": f"{g}{h}{i}", "league": "E0" if g == "top" else "E1", "group": g,
                                 "half": h, "week": f"{g}:{i % 300}", "side": s, "q_pre": q, "q_close": q + drift,
                                 "drift": drift, "band": min(int(q / pdt.BAND), 19), "picked": picked,
                                 "favourite": picked})
    t = pd.DataFrame(rows)
    t["excess"] = t["drift"] - t.groupby(["group", "half", "band"])["drift"].transform("mean")
    return t


def test_a_clear_shift_in_both_halves_is_consistent_and_says_which_way():
    out = pdt.judge(_table(0.003))
    assert all(out[g]["consistent"] and out[g]["word"] == "shortened" for g in pdt.GROUPS)
    s = pdt.sentence(out["europe"])
    assert s.startswith("Other European divisions: from the posted price to kickoff, our picked sides shortened")
    assert pdt.TIMING in s.lower() and pdt.STAKE in s


def test_no_shift_is_no_consistent_drift_and_too_few_matches_says_so():
    out = pdt.judge(_table(0.0))
    assert all(not out[g]["consistent"] for g in pdt.GROUPS)
    assert "no consistent drift measured" in pdt.sentence(out["top"])
    few = pdt.judge(_table(0.003, n=300))
    assert few["top"]["enough_matches"] is False and "too few matches" in pdt.sentence(few["top"])


def test_the_export_carries_each_groups_sentence_or_says_why_not(tmp_path):
    import json
    import soccer_export as sx
    out = pdt.judge(_table(0.003))
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"groups": out, "sentences": {g: pdt.sentence(v) for g, v in out.items()},
                             "generated": "2026-12-22T15:45:00Z", "plan_registered_at": "x"}, default=float))
    d = sx.pick_drift(f)
    assert d["groups"]["top"]["sentence"] == pdt.sentence(out["top"]) and d["groups"]["top"]["word"] == "shortened"
    assert set(d["groups"]["top"]["halves"]["2019-2021"]) == {"n", "mean", "lo", "hi"}
    assert "extra" in d["not_measured"]
    assert sx.pick_drift(tmp_path / "none.json") == {"missing_reason": "the pick-drift test has not been run"}
    f.write_text("{")
    assert "could not be read" in sx.pick_drift(f)["missing_reason"]


def test_the_record_tab_reads_the_sentence_and_adds_no_result_word():
    from pathlib import Path
    js = (Path(__file__).resolve().parents[2] / "app" / "app.js").read_text()
    body = js[js.index("function driftCard"):js.index("// ---------------------------------------------------------------- method")]
    assert "G[g].sentence" in body and "D.missing_reason" in body
    for word in ("shortened", "lengthened", "no consistent"):
        assert word not in body
