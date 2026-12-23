"""G1-09: a data-quality audit of every graded pick, worst miss first.

Each sport's module (nfl/engine/nfl_miss_audit.py, soccer/engine/
soccer_miss_audit.py, engine/ufc_miss_audit.py) runs its fixed checks on
EVERY graded pick - not only the misses, so the results do not decide what
gets checked - and hands this module one row per pick:

    {"id": the pick's key in its log, "loss": -ln(the chance our pick gave
     what happened), "missed": bool, "flags": [{"check": name, "source":
     the file and row it read, ...its evidence}], "unchecked": [checks that
     could not be run on this pick, e.g. no logged id]}

summary() counts each check's flags (and how many picks it could check),
says whether flags fall in misses more often than in hits (descriptive,
nothing is decided from it) and lists the K worst misses by loss with their
flags. A flag never voids a pick: voiding stays with each sport's existing
void reasons or a data-fix pull request.

The file carries no run time, only the last graded pick's own time: the same
inputs write the same bytes.
"""
import json
from pathlib import Path

WORST = 10
RULE = ("A flag never voids a pick: voiding stays with the existing void reasons or a data-fix pull "
        "request. Every graded pick is checked, not only the misses.")


def summary(rows, checks, k=WORST, through=None):
    """The audit's payload. `checks`: {name: what it checks, in a sentence}."""
    rows = sorted(rows, key=lambda r: str(r["id"]))
    misses = [r for r in rows if r["missed"]]
    hits = [r for r in rows if not r["missed"]]
    out = {}
    for name, what in checks.items():
        def flagged(rs):
            return sum(1 for r in rs if any(f["check"] == name for f in r["flags"]))

        def checked(rs):
            return sum(1 for r in rs if name not in (r.get("unchecked") or ()))
        m_chk, h_chk = checked(misses), checked(hits)
        m_fl, h_fl = flagged(misses), flagged(hits)
        out[name] = {"what": what, "checked": m_chk + h_chk, "flagged": m_fl + h_fl,
                     "not_checked": len(rows) - m_chk - h_chk,
                     "misses": {"checked": m_chk, "flagged": m_fl, "share": m_fl / m_chk if m_chk else None},
                     "hits": {"checked": h_chk, "flagged": h_fl, "share": h_fl / h_chk if h_chk else None}}
    worst = sorted(misses, key=lambda r: (-r["loss"], str(r["id"])))[:k]
    return {"graded": len(rows), "misses": len(misses), "through": through, "checks": out,
            "worst": [{"id": r["id"], "loss": round(r["loss"], 6), "flags": r["flags"],
                       **{k2: v for k2, v in r.items() if k2 not in ("id", "loss", "flags", "missed", "unchecked")}}
                      for r in worst],
            "flagged_picks": [{"id": r["id"], "missed": r["missed"], "flags": r["flags"]}
                              for r in rows if r["flags"]],
            "rule": RULE,
            "reading": "Flags in misses against flags in hits is descriptive: a check that fires more often "
                       "on misses points at an input worth fixing, and decides nothing by itself."}


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, sort_keys=True, allow_nan=False, default=str) + "\n"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return path
