"""G1-09: the data-quality audit of every graded soccer pick, worst miss first.

Three fixed checks on every settled pick (shared/pick_audit.py counts them
and writes soccer/data/miss_audit.json):

  result_corrected    the result it was graded on was later corrected (its
                      `corrections`: a feed's score that football-data.co.uk,
                      the record, contradicted, or the like)
  result_provisional  it is graded on the feeds' result; football-data.co.uk
                      has not posted the match yet
  kickoff_sources_disagree
                      the kickoff sources gave different times for the match
                      (`kickoff_sources`, kept only where they differ) - a
                      pick could have closed on the wrong time

A flag never voids a pick: voiding stays with soccer_log's own reasons.
"""
import math
import sys
from pathlib import Path

import soccer_data as sd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import pick_audit  # noqa: E402

OUT = sd.DATA / "miss_audit.json"
LOG = "soccer/data/prediction_history.json (with its monthly archive)"
CHECKS = {
    "result_corrected": "the result the pick was graded on was later corrected",
    "result_provisional": "graded on the feeds' result; football-data.co.uk has not posted the match yet",
    "kickoff_sources_disagree": "the kickoff sources gave different times for the match",
}
KEY = {"H": "p_h", "D": "p_d", "A": "p_a"}


def rows(log):
    out = []
    for mid, p in sorted(log.get("picks", {}).items()):
        fin = p.get("final") or {}
        if p.get("void") or p.get("correct") is None or fin.get("result") not in KEY or p.get(KEY[fin["result"]]) is None:
            continue
        flags = []
        src = f"{LOG} picks[{mid}]"
        if p.get("corrections"):
            flags.append({"check": "result_corrected", "corrections": p["corrections"], "source": f"{src}.corrections"})
        if fin.get("provisional"):
            flags.append({"check": "result_provisional", "graded_on": fin.get("source"), "seen_at": fin.get("seen_at"),
                          "source": f"{src}.final"})
        ks = p.get("kickoff_sources") or {}
        if len(set(ks.values())) > 1:
            flags.append({"check": "kickoff_sources_disagree", "times": ks, "logged_kickoff": p.get("kickoff"),
                          "source": f"{src}.kickoff_sources"})
        q = float(p[KEY[fin["result"]]])
        out.append({"id": mid, "loss": -math.log(min(max(q, 1e-12), 1.0)), "missed": not p["correct"],
                     "flags": flags, "unchecked": [], "league": p.get("league"), "pick": p.get("pick"),
                     "pick_prob": p.get("pick_prob"), "result": fin.get("result"), "kickoff": p.get("kickoff")})
    return out


def audit(log, path=OUT):
    rs = rows(log)
    through = max((r["kickoff"] for r in rs if r.get("kickoff")), default=None)
    payload = dict(pick_audit.summary(rs, CHECKS, through=through), sport="soccer", log=LOG)
    pick_audit.write(path, payload)
    return payload
