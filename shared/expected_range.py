"""G1-20: the season-to-date "expected range" line on each Record card.

From the chances we logged, the exact distribution of how many picks should
have come right (each pick an independent coin with its own chance: the
Poisson-binomial), and its central LEVEL range: lo is the largest count with
P(fewer than lo) at most (1 - LEVEL) / 2, hi the smallest with P(more than
hi) at most the same, so the range holds the count at least LEVEL of the
time when the chances are right. The block says where the real count fell -
the word is chosen here, never in an app - with a fixed caveat:

    {"right": 95, "settled": 130, "lo": 88, "hi": 101, "level": 0.9,
     "expected": 94.6, "miss_rate": the exact chance of landing outside,
     "word": "inside" | "more than" | "fewer than", "sentence": ..., "caveat": ...,
     "scope": what the count covers, e.g. "in the 2026 season"}

or, with nothing settled, {"settled": 0, "reason": ..., "scope": ...}.

The replay over past seasons (engine/experiments/expected_range_replay.py,
pre-registered) is its proof; `replay` carries that sport's result into
the block, and where the replay found the range missed too often the block
says so.
"""
import json
from pathlib import Path

LEVEL = 0.90
REPLAY = Path(__file__).resolve().parents[1] / "engine" / "experiments" / "expected_range_replay.json"
CAVEAT = ("Outside the range means our chances ran too high or too low this season, not that a streak will "
          "continue. The range is what the chances shown would give if they were right; it is not a promise.")
SENTENCES = {
    "inside": "That is inside the range.",
    "more than": "That is more than the range: more right than our chances expected.",
    "fewer than": "That is fewer than the range: fewer right than our chances expected.",
}
REPLAY_MISSED = ("Replayed over past seasons, the count fell outside this range more often than the range "
                 "allows, so read it loosely.")
NOTHING = "nothing settled yet"


def distribution(chances):
    """P(exactly k right) for k = 0..n, exactly (dynamic programming)."""
    pmf = [1.0]
    for p in chances:
        p = min(max(float(p), 0.0), 1.0)
        nxt = [0.0] * (len(pmf) + 1)
        for k, w in enumerate(pmf):
            nxt[k] += w * (1 - p)
            nxt[k + 1] += w * p
        pmf = nxt
    return pmf


def central_range(chances, level=LEVEL):
    """(lo, hi, the exact chance of landing outside [lo, hi])."""
    pmf = distribution(chances)
    tail = (1 - level) / 2
    below, lo = 0.0, 0
    while lo < len(pmf) - 1 and below + pmf[lo] <= tail + 1e-12:
        below += pmf[lo]
        lo += 1
    above, hi = 0.0, len(pmf) - 1
    while hi > 0 and above + pmf[hi] <= tail + 1e-12:
        above += pmf[hi]
        hi -= 1
    return lo, hi, below + above


def replay(sport, path=REPLAY):
    """This sport's line of the registered replay's result, or None before
    it has run: {"units", "outside", "expected_outside", "bound", "ok"}."""
    try:
        data = json.loads(Path(path).read_text())
        s = data["body"]["by_sport"][sport]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {k: s.get(k) for k in ("units", "outside", "expected_outside", "bound", "ok")}


def word(right, lo, hi):
    return "inside" if lo <= right <= hi else ("more than" if right > hi else "fewer than")


def block(outcomes, scope, level=LEVEL, replay=None):
    """outcomes: [(chance our pick gave, right?)] of the settled picks in
    scope. replay: this sport's line of the registered replay's result
    ({"outside", "seasons", "bound", "ok"}) or None."""
    outcomes = [(float(p), bool(r)) for p, r in outcomes if p is not None]
    if not outcomes:
        return {"settled": 0, "reason": NOTHING, "scope": scope}
    chances = [p for p, _ in outcomes]
    right = sum(r for _, r in outcomes)
    lo, hi, miss = central_range(chances, level)
    w = word(right, lo, hi)
    out = {"right": right, "settled": len(outcomes), "lo": lo, "hi": hi, "level": level,
           "expected": sum(chances), "miss_rate": miss, "word": w, "sentence": SENTENCES[w],
           "caveat": CAVEAT, "scope": scope}
    if replay is not None:
        out["replay"] = replay
        if replay.get("ok") is False:
            out["caveat"] = CAVEAT + " " + REPLAY_MISSED
    return out
