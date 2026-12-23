"""B1-07 step 0: the timing audit of the weekly roster status, run before
any feature work, reading no touchdown or yard.

The approver's gate: if more than 1% of reserve-status rows (roster_weekly
status RES, nfl_data.load_roster_history) belong to players who still took
an offensive snap that week (nfl_td's lines), the status is dated after the
game - a leak - and B1-07 stops. Also counted: players listed Out who show
reserve status within the next four weeks. Seasons with snap counts
(nfl_data.FIRST_SNAP_SEASON on).

Result (reserve_audit.json, 2026-12-23): 1,520 of 19,281 RES rows (7.9%)
took a snap that week, so B1-07 STOPS here. Nearly all of them are RES rows
with the active description code A01 in 2013-2015 (65-69% of those
seasons' RES rows snapped); from 2016 on 0.65% (2016) and 0.0% (2017-2026).
Of the rows with a reserve description code (R01 injured reserve, R04,
R48, ...), 26 of 11,498 (0.2%) took a snap. Re-opening B1-07 with reserve read
from the description codes, or from 2016 on, is the owner's call; it was
not done here.

    python nfl/engine/experiments/reserve_audit.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nfl_data as nd  # noqa: E402
import nfl_td as nt    # noqa: E402

OUT = Path(__file__).with_suffix(".json")
GATE = 0.01


def audit():
    r = nd.load_roster_history()
    games = nd.load_games().set_index("game_id")
    lines = nt.load_lines()
    ln = lines[lines["in_snaps"]]
    snapped = set(zip(ln["game_id"].map(games["season"]).astype(int), ln["game_id"].map(games["week"]).astype(int),
                      ln["gsis_id"]))
    r = r[r["season"] >= nd.FIRST_SNAP_SEASON].copy()
    r["snapped"] = [(int(s), int(w), j) in snapped for s, w, j in zip(r["season"], r["week"], r["gsis_id"])]
    res = r[r["status"] == "RES"]
    codes = res.groupby("status_description_abbr")["snapped"].agg(["size", "sum"]).sort_values("size", ascending=False)
    coded = r[r["status_description_abbr"].astype(str).str.match(r"^R\d")]
    inj = nd.load_injuries().dropna(subset=["gsis_id"])
    outl = inj[inj["report_status"] == "Out"][["season", "week", "gsis_id"]].drop_duplicates()
    resk = set(zip(res["season"], res["week"], res["gsis_id"]))
    later = [any((s, w2, j) in resk for w2 in range(w + 1, w + 5))
             for s, w, j in zip(outl["season"], outl["week"], outl["gsis_id"])]
    share = float(res["snapped"].mean())
    return {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "gate": GATE,
            "reserve_rows": int(len(res)), "snapped": int(res["snapped"].sum()), "share": share,
            "stop": bool(share > GATE),
            "by_season": {int(k): round(float(v), 4) for k, v in res.groupby("season")["snapped"].mean().items()},
            "by_code": {str(k): [int(a), int(b)] for k, (a, b) in codes.head(12).iterrows()},
            "reserve_codes_R": {"rows": int(len(coded)), "snapped": int(coded["snapped"].sum())},
            "out_then_reserve_within_4_weeks": {"out_rows": int(len(outl)), "share": float(np.mean(later))}}


if __name__ == "__main__":
    out = audit()
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("reserve_rows", "snapped", "share", "stop", "reserve_codes_R")}))
