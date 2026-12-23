"""G1-09: the data-quality audit of every graded UFC pick, worst miss first.

Two fixed checks on every graded bout - its most recent pick logged before
the card, one per bout as the record counts it (shared/pick_audit.py counts
them and writes engine/data/miss_audit.json):

  bout_changed   engine/data/fight_changes.csv has a row for the bout: one of
                 its corners stepped in as a replacement on that card
  stale_price    the market price behind the pick (market_fetched_at) was
                 more than STALE_HOURS old at the card's first bout
                 (first_start; the card's date at 00:00 UTC where none)

A pick logged with no price time is counted as not checked for staleness.
A flag never voids a pick: voiding stays with grade.not_graded's reasons.
"""
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE.parent / "shared"))
import pick_audit  # noqa: E402

DATA = ENGINE / "data"
OUT = DATA / "miss_audit.json"
CHANGES = DATA / "fight_changes.csv"
LOG = "engine/data/prediction_history.json"
STALE_HOURS = 72
CHANGE_DAYS = 2
CHECKS = {
    "bout_changed": "a corner stepped in as a replacement on that card (engine/data/fight_changes.csv)",
    "stale_price": f"the price behind the pick was more than {STALE_HOURS} hours old at the first bout",
}


def _day(x):
    try:
        return datetime.strptime(str(x)[:10], "%Y-%m-%d")
    except ValueError:
        return None


def _utc(x):
    try:
        t = pd.Timestamp(x)
    except (TypeError, ValueError):
        return None
    if pd.isna(t):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def bouts(history):
    """One graded pick per bout: grade.deduplicate's most recent pick
    logged before the card, and of two logged for one bout within
    grade.DATE_TOLERANCE (a renamed card), the more recent."""
    from grade import DATE_TOLERANCE, deduplicate
    from name_resolution import norm_name
    kept = []
    for p in deduplicate((history or {}).get("predictions", [])):
        if p.get("status") not in ("correct", "incorrect") or _day(p.get("event_date")) is None:
            continue
        pair = tuple(sorted((norm_name(p.get("red_corner")), norm_name(p.get("blue_corner")))))
        d = _day(p["event_date"])
        twin = next((i for i, (q, e, _) in enumerate(kept) if q == pair and abs(e - d) <= DATE_TOLERANCE), None)
        if twin is None:
            kept.append((pair, d, p))
        elif str(p.get("timestamp") or "") > str(kept[twin][2].get("timestamp") or ""):
            kept[twin] = (pair, d, p)
    return kept


def changes(path=CHANGES):
    """[(norm name of who stepped in, card date, csv line)]."""
    from name_resolution import norm_name
    if not Path(path).exists():
        return []
    f = pd.read_csv(path, dtype=str)
    return [(norm_name(r.stepped_in), _day(r.event_date), i + 2, r.event_name, r.replaced)
            for i, r in enumerate(f.itertuples(index=False)) if isinstance(r.stepped_in, str) and _day(r.event_date)]


def rows(history, change_rows=None):
    change_rows = changes() if change_rows is None else change_rows
    out = []
    for pair, d, p in bouts(history):
        flags, unchecked = [], []
        bid = f"{str(p.get('event_date'))[:10]} {p.get('red_corner')} vs {p.get('blue_corner')}"
        for who, day, line, event, replaced in change_rows:
            if who in pair and abs(day - d) <= timedelta(days=CHANGE_DAYS):
                flags.append({"check": "bout_changed", "stepped_in": who, "replaced": replaced, "event": event,
                              "source": f"engine/data/fight_changes.csv line {line}"})
                break
        start = _utc(p.get("first_start")) or _utc(str(p.get("event_date"))[:10])
        seen = _utc(p.get("market_fetched_at"))
        if start is None or seen is None:
            unchecked.append("stale_price")
        else:
            age = (start - seen).total_seconds() / 3600.0
            if age > STALE_HOURS:
                flags.append({"check": "stale_price", "age_h": round(age, 2),
                              "market_fetched_at": p.get("market_fetched_at"),
                              "first_start": p.get("first_start"),
                              "source": f"{LOG} predictions[{p.get('fight_id')} at {p.get('timestamp')}]"})
        q = float(p["win_probability"]) if p["status"] == "correct" else 1.0 - float(p["win_probability"])
        out.append({"id": bid, "loss": -math.log(min(max(q, 1e-12), 1.0)), "missed": p["status"] != "correct",
                    "flags": flags, "unchecked": unchecked, "pick": p.get("predicted_winner"),
                    "win_probability": p.get("win_probability"), "winner": p.get("actual_winner"),
                    "event": p.get("event_name")})
    return out


def audit(history, path=OUT, change_rows=None):
    rs = rows(history, change_rows)
    through = max((r["id"][:10] for r in rs), default=None)
    payload = dict(pick_audit.summary(rs, CHECKS, through=through), sport="UFC", log=LOG)
    pick_audit.write(path, payload)
    return payload
