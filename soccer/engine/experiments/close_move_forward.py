"""G1-05's soccer forward test: when our model disagreed with the price we
logged, did the price then move toward the model by the close?

PRE-REGISTERED PLAN - written 2026-12-23, before any match it judges was
logged. A forward test: it reads only picks first logged after this plan
was registered, and it is run once, on or after 2027-07-20.

  The picks. Every pick in soccer/data/prediction_history.json first logged
  (first_logged) at or after this plan's registered_at, kickoff on or
  before 2027-06-30, settled (final, not void), logged with a price
  (`market`, the three chances with the margin removed, as of prices_at)
  and the model's own three chances (`model`), with a closing price
  (close_prob: football-data.co.uk's closing averages, margin removed -
  soccer_close.attach, G1-05's ledger). A pick without one of them is left
  out and counted with the reason.

  The measure. Three rows per match, one per result o in H, D, A:
  x = model p_o - market p_o (how far the model sat from the price we
  logged), y = close_o - market p_o (how far the price moved by the close).
  The slope of y on x, with an intercept, by least squares; its standard
  error clustered by the ISO week of kickoff (shared/cluster_slope.py: a
  match's three rows, and a weekend's matches, share their news). A slope
  above zero says the price moved toward our model.

  The rule. PASS if slope / se > 1.644854 (one-sided, 5%). Required for the
  verdict to stand: at least 90% of the settled priced picks in the window
  have a close; below that the test is reported NOT RUN with the coverage,
  and nothing is decided.

  What follows. A pass leads to a registered test of a larger model share
  in the priced pick; a fail is reported and changes nothing. Neither
  changes a pick by itself. The result goes to performance.json
  (track_record.close_record.forward_test), not the phone.

  What was seen before. --dry-run on the picks settled before registration
  (kickoffs 2026-10-26 to 2026-12-21; already seen, none in this test):
  1,126 priced matches with a close, 9 weeks, slope 0.033, se 0.028 (z
  1.16).

  Smallest detectable effect. The clustered se shrinks with the number of
  weeks: the window holds about 25 weeks with matches (2026-12-23 to
  2027-06-30, less the winter breaks), so se about 0.028 x sqrt(9 / 25) =
  0.017, and a slope of (1.644854 + 0.841621) x 0.017 = 0.042 is caught
  80% of the time. The seen slope, 0.033, is below that: underpowered for
  an effect that size: a fail is not evidence of no effect. Nine weeks
  give a rough se, so this estimate is itself rough. The kind "price moves
  toward the model" has no past effects in scripts/registered/
  registry.json: no yardstick.

POST-REGISTRATION NOTES - added after registration. Nothing above this line
changes: its sha256 is in close_move_forward_plan.sha256.

    cd soccer/engine && python experiments/close_move_forward.py [--dry-run | --register]
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
ROOT = ENGINE.parent.parent
for p in (ENGINE, ROOT / "shared"):
    sys.path.insert(0, str(p))
import cluster_slope  # noqa: E402
import prereg_v1 as pr  # noqa: E402

HORIZON_KICKOFF = "2027-06-30"
NOT_BEFORE = "2027-07-20"
COVERAGE = 0.90
Z = 1.644854
POWER_Z = 0.841621
KEYS = (("H", "p_h"), ("D", "p_d"), ("A", "p_a"))
TEST = pr.Test(__file__, __doc__, inputs={}, not_before=NOT_BEFORE)


def _week(kickoff):
    import pandas as pd
    t = pd.Timestamp(kickoff)
    y, w, _ = t.isocalendar()
    return f"{y}-W{w:02d}"


def rows(log, since, through=HORIZON_KICKOFF):
    """([(x, y, week)], {reason: count}, settled priced picks, those with a close)."""
    out, left, priced, closed = [], {}, 0, 0
    for p in (log.get("picks") or {}).values():
        if str(p.get("first_logged", "")) < since or str(p.get("kickoff", ""))[:10] > through:
            continue
        if p.get("void") or not p.get("final"):
            left["not settled or void"] = left.get("not settled or void", 0) + 1
            continue
        mk, md, c = p.get("market") or {}, p.get("model") or {}, p.get("close_prob")
        if not all(mk.get(k) is not None for _, k in KEYS):
            left["no price logged"] = left.get("no price logged", 0) + 1
            continue
        priced += 1
        if not all(md.get(k) is not None for _, k in KEYS):
            left["no model chances logged"] = left.get("no model chances logged", 0) + 1
            continue
        if not c:
            why = p.get("close_reason") or "no close posted yet"
            left[why] = left.get(why, 0) + 1
            continue
        closed += 1
        wk = _week(p["kickoff"])
        out += [(md[k] - mk[k], c[o] - mk[k], wk) for o, k in KEYS]
    return out, left, priced, closed


def fit(rs):
    return cluster_slope.slope([r[0] for r in rs], [r[1] for r in rs], [r[2] for r in rs])


def _with_closes(log):
    import soccer_close
    import soccer_data as sd
    soccer_close.attach(log, sd.load_matches(leagues="all"))
    return log


def dry_run(test):
    import soccer_log as sl
    log = _with_closes(sl.load())
    rs, left, priced, closed = rows(log, "", "2026-12-31")
    f = fit(rs)
    kick = sorted(p["kickoff"][:10] for p in log["picks"].values()
                  if p.get("close_prob") and (p.get("market") or {}).get("p_h") is not None)
    return {"seen": f, "matches": closed, "priced": priced, "left_out": left,
            "kickoffs": [kick[0], kick[-1]] if kick else None}


def judge(test, stored):
    import soccer_log as sl
    log = _with_closes(sl.load())        # a close posted since the last run, on this copy only
    rs, left, priced, closed = rows(log, stored["registered_at"])
    f = fit(rs)
    share = closed / priced if priced else None
    rule = (f"PASS if the week-clustered slope of (close - logged price) on (model - logged price) over H, D and A "
            f"is above zero, z > {Z} (one-sided 5%), with at least {COVERAGE:.0%} of the settled priced picks closed")
    primary = {"slope": f["slope"], "se": f["se"], "z": f["z"], "matches": closed, "weeks": f["clusters"],
               "coverage": share}
    body = {"fit": f, "left_out": left, "priced": priced, "closed": closed}
    if share is None or share < COVERAGE or f["z"] is None:
        return pr.not_run(f"{closed} of {priced} settled priced picks have a close, below the "
                          f"{COVERAGE:.0%} the plan requires" if priced else "no settled priced picks",
                          rule, primary), body
    return pr.verdict(f["z"] > Z, rule, primary), body


if __name__ == "__main__":
    sys.exit(TEST.main(sys.argv[1:], run=judge, dry_run=dry_run))
