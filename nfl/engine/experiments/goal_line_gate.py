"""B1-04 step 0, the approver's kill switch: before building goal-line
"expected TDs" from where touches happen, read the 2014-2019 (DEV)
"both - coach" number experiments/coach_td.py already computes - the
player's own red-zone and goal-to-go carry and target shares
(coach_td.PLAYER_RZ_FEATURES and xtd_rz_e) added on top of the coach set.
"If the old red-zone shares added nothing on top of the coach set there,
stop." DEV only; no later season is read.

Run once on 2026-12-23 (goal_line_gate.json): both - coach = +0.000047
log loss per player-game (SE 0.000081, 38,036 rows in 1,602 games): the
shares added nothing (slightly worse). B1-04 stops here; the yard-bucket
feature, the air-yards play-by-play column and its re-sync are not built.

    python nfl/engine/experiments/goal_line_gate.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import coach_td as ct  # noqa: E402
import nfl_td as td    # noqa: E402

OUT = Path(__file__).with_suffix(".json")


def main():
    t0 = time.time()
    games, lines, approach, players = ct.load_inputs()
    base = td.build_base(games, lines)
    f = ct.build(games, lines, approach, players, ct.CHOSEN, base=base)
    preds = ct.walk_forward(f, ["coach", "both", "player_rz", "base"], end=ct.DEV[1])
    sel = (td.labelled(f) & f["season"].between(*ct.DEV)).to_numpy()
    cols = {c: preds[c].to_numpy(float) for c in preds}
    out = {k: ct.paired(f, cols[a], cols[b], sel) for k, (a, b) in {
        "both - coach": ("both", "coach"), "coach - base": ("coach", "base"),
        "player_rz - base": ("player_rz", "base")}.items()}
    out["period"] = list(ct.DEV)
    out["features_both_minus_coach"] = [c for c in ct.FEATURE_SETS["both"] if c not in ct.FEATURE_SETS["coach"]]
    out["gate"] = "stop" if out["both - coach"]["diff"] >= 0 else "go on to the DEV gate (-0.0002)"
    out["seconds"] = round(time.time() - t0, 1)
    text = json.dumps(out, indent=1)
    if not OUT.exists():
        OUT.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
