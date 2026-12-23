"""G1-05: the closing price beside every graded soccer pick.

Once football-data.co.uk, the record, has posted a match, its pick gets:

    close_prob     {"H", "D", "A"}: the closing average prices (AvgCH/D/A, the
                   match file's avgc_h/d/a), the margin removed in proportion
                   (soccer_backtest.no_vig, the rule the logged market uses)
    close_source   where it came from
    price_age_h    hours from the logged prices' time (prices_at) to kickoff;
                   None with price_age_reason for a pick logged with no price
and close_reason where football-data.co.uk posted the match with no closing
average. A pick whose match it has not posted yet gets nothing until it does.
These are graded facts like `final`: written once and kept, never read by a
model, and not shown on the phone (performance.json's
track_record.close_record counts them).
"""
import sys
from pathlib import Path

import pandas as pd

import soccer_backtest as bt
import soccer_log as sl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import forward_status  # noqa: E402

FORWARD = Path(__file__).resolve().parent / "experiments" / "close_move_forward.py"

CLOSE_SOURCE = "football-data.co.uk closing average prices (AvgCH/D/A), margin removed in proportion"
NO_CLOSE = "football-data.co.uk posted this match with no closing average price"
NO_PRICE = "no price was logged with this pick"


def _close_of(r):
    row = pd.DataFrame([{c: getattr(r, c, None) for c in bt.PRICE_SETS["close"]}])
    q = bt.no_vig(row, "close").iloc[0]
    return None if q.isna().any() else {"H": float(q["p_h"]), "D": float(q["p_d"]), "A": float(q["p_a"])}


def _hours(at, kickoff):
    try:
        a, k = sl.naive_utc(at), sl.naive_utc(kickoff)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(a) or pd.isna(k) else round((k - a).total_seconds() / 3600.0, 2)


def attach(log, matches):
    """Write the close fields onto every settled pick that has none yet, from
    football-data.co.uk's row for its match (found as grading finds it: by id,
    else by pairing). Returns how many picks gained a close."""
    by_id, by_pair = sl._index(matches)
    gained = 0
    for mid, p in log.get("picks", {}).items():
        if p.get("void") or not p.get("final") or p.get("close_prob") is not None:
            continue
        r = by_id.get(mid) or sl.by_pairing(by_pair, p)
        if r is None:
            continue                       # not posted by football-data.co.uk yet: looked at again next run
        c = _close_of(r)
        if c is None:
            p["close_reason"] = NO_CLOSE
        else:
            p["close_prob"], p["close_source"] = c, CLOSE_SOURCE
            p.pop("close_reason", None)
            gained += 1
        if p.get("prices_at") and p.get("market"):
            p["price_age_h"] = _hours(p["prices_at"], p.get("kickoff"))
            p.pop("price_age_reason", None)
        else:
            p["price_age_h"], p["price_age_reason"] = None, NO_PRICE
    return gained


def record(log, by=None):
    """Coverage of the close beside the settled picks (pooled, or per value
    of `by`): settled, with a close, priced, priced with a close, why the
    rest have none, the median age of the logged price at kickoff."""
    def tally(ps):
        settled = [p for p in ps if not p.get("void") and p.get("final") and p.get("correct") is not None]
        priced = [p for p in settled if p.get("market")]
        missing = {}
        for p in settled:
            if p.get("close_prob") is None:
                why = p.get("close_reason") or "football-data.co.uk has not posted the match yet"
                missing[why] = missing.get(why, 0) + 1
        ages = sorted(float(p["price_age_h"]) for p in priced if p.get("price_age_h") is not None)
        return {"settled": len(settled), "with_close": sum(p.get("close_prob") is not None for p in settled),
                "priced": len(priced), "priced_with_close": sum(p.get("close_prob") is not None for p in priced),
                "missing": missing, "median_price_age_h": ages[len(ages) // 2] if ages else None}
    picks = list(log.get("picks", {}).values())
    out = {"source": CLOSE_SOURCE, "all": tally(picks),
           # G1-05's forward test: registered, then judged once after 2027-06-30.
           "forward_test": forward_status.status(FORWARD),
           "note": "graded facts beside each pick, never a model input and not shown on the phone"}
    if by is not None:
        groups = {}
        for p in picks:
            groups.setdefault(by(p), []).append(p)
        out["by"] = {k: tally(v) for k, v in sorted(groups.items())}
    return out
