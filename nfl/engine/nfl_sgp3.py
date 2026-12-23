"""Same-game tickets, v3 (C1-02): v2 with MEDIUM changed - a SHADOW, built
beside v2's tickets and shown in the stake box where it differs, until its
pre-registered test on Stake's own quotes decides
(experiments/sgp3_medium_test.py). No live ticket is v3's until then.

WHY. A scorer on the winning side and a high-scoring game go together, so
a MEDIUM slip of the pick's own scorer, the pick's result and the OVER
lands more often than the same slip with the UNDER or the other team's
scorer. But Stake's bet builder shortens exactly those linked slips, so a
likelier slip may pay less; only Stake's two quotes for the same game can
say whether it pays enough less to undo the gain.

THE RULE. v2's (nfl_sgp2: the same games, pool, floors, use cap, build
order and grading), with two changes:

  MEDIUM  its TD leg is the best at TD_FLOOR or more ON THE PICK'S TEAM (none:
          no MEDIUM, and why). Its third slot is v2's - the best of the
          TOTAL legs and the TD legs at the floor on other players - except
          that the only TOTAL it may take is the OVER, unless the UNDER's
          no-vig chance beats the OVER's by more than UNDER_BY, when it is
          the UNDER.
  SMALL   the TD from the pick's team only: v2's fallback to the game's
          best TD is dropped (C1-03). It fired in none of the 1,016
          replayed SMALL tickets under v2's current bars, so this is a tidy
          that changes no ticket; a game whose pick's team has no TD at the
          floor gets no SMALL, and why.

ROOKIE and LARGE keep v2's rule. MEDIUM is built before LARGE, so a
different MEDIUM can change which legs LARGE finds under the use cap; the
replay counts how often (report-only).
"""

import nfl_sgp as sgp
import nfl_sgp2 as sgp2

# FOUND IN THE REPLAY (experiments/sgp3_medium_test.py, run once
# 2026-12-23): the docstring's "fired in none of the 1,016 replayed SMALL
# tickets" is the approved spec's count; this rule's own replay found SMALL
# changed in one game of 2014-2025 (sgp3_medium_replay.json small_changed).
# The docstring keeps its words - it is the rule as registered.

VERSION = "sgp-v3"
UNDER_BY = 0.05
KINDS = sgp2.KINDS
LEGS = sgp2.LEGS


def no_own_td(td_floor):
    return f"no TD leg on the pick's team with a chance of {sgp2.pct(td_floor)} or more"


def _own_td(floor, pick_team):
    return lambda leg: floor(leg) and leg.get("team") == pick_team


def total_side(pool_):
    """The TOTAL MEDIUM may take: the OVER, unless the UNDER's chance beats
    it by more than UNDER_BY. None when the side is used up (the cap) or not
    on file; never the other side instead."""
    over, under = pool_.find("TOTAL:OVER"), pool_.find("TOTAL:UNDER")
    if over is None and under is None:
        return None
    side = under if over is None or (under is not None and under["chance"] > over["chance"] + UNDER_BY) else over
    return side if pool_.available(side) else None


def _small(pool_, small, floor, pick_team, td_floor):
    return sgp._slots((pool_.best(_own_td(floor, pick_team)), no_own_td(td_floor)),
                      (pool_.best(sgp._is_result), sgp2.NO_RESULT))


def _medium(pool_, small, floor, pick_team, td_floor):
    td = pool_.best(_own_td(floor, pick_team))
    side = total_side(pool_)

    def third():
        return pool_.best(lambda leg: (side is not None and leg["key"] == side["key"]) or (
            floor(leg) and leg["gsis_id"] != td["gsis_id"]))
    return sgp._slots((td, no_own_td(td_floor)), (pool_.best(sgp._is_result), sgp2.NO_RESULT),
                      (third, sgp2.no_third(td_floor)))


_FILL = {"small": _small, "rookie": sgp2._rookie, "medium": _medium, "large": sgp2._large}


def build_tickets(legs, pick_team, p_pick, confident=sgp2.CONFIDENT, td_floor=sgp2.TD_FLOOR):
    """The game's four v3 tickets, as nfl_sgp2.build_tickets builds v2's,
    with this module's SMALL and MEDIUM."""
    why = sgp2._gate(pick_team, p_pick, confident, td_floor)
    if why is not None:
        return [sgp._unbuilt(kind, why) for kind in KINDS]
    pool_, floor, small, out = sgp._Pool(sgp2.pool(legs, pick_team, td_floor)), sgp2._floor_td(td_floor), None, []
    for kind in KINDS:
        chosen, reason = _FILL[kind](pool_, small, floor, pick_team, td_floor)
        if chosen is None:
            out.append(sgp._unbuilt(kind, reason))
            continue
        assert len(chosen) == LEGS[kind], (kind, chosen)
        pool_.take(chosen)
        if kind == "small":
            small = chosen
        out.append(sgp._ticket(kind, chosen))
    return out


def keys(ticket):
    """A ticket's legs as a set of keys (None when unbuilt)."""
    return frozenset(leg["key"] for leg in ticket["legs"]) if ticket and ticket.get("built") else None


def medium_shadow(v2_tickets, v3_tickets):
    """v3's MEDIUM where it differs from v2's - built on other legs, or
    unbuilt where v2's is built (with why) - else None."""
    m2 = next((t for t in v2_tickets if t["kind"] == "medium"), None)
    m3 = next((t for t in v3_tickets if t["kind"] == "medium"), None)
    if m2 is None or m3 is None or keys(m2) == keys(m3):
        return None
    return m3


def change(v2, v3):
    """How v3's MEDIUM differs from v2's, for the report: which of the TD's
    team and the total's side moved ("td", "total", "both", "other") or
    "unbuilt" when v3's is not built."""
    if not v3.get("built"):
        return "unbuilt"
    if not v2.get("built"):
        return "other"
    def part(t, kind):
        return {leg["key"] for leg in t["legs"] if leg["kind"] == kind}
    td = part(v2, "TD") != part(v3, "TD")
    total = part(v2, "TOTAL") != part(v3, "TOTAL")
    return "both" if td and total else "td" if td else "total" if total else "other"


def shape(ticket):
    """The slip's shape in the quote journal's words (as the app's
    quoteShape): TD(own) / TD(other) against the result leg's team, WIN or
    SPREAD, OVER or UNDER, joined by +."""
    legs = ticket.get("legs") or []
    res = next((leg for leg in legs if leg["kind"] in ("WIN", "SPREAD")), None)
    team = res["key"].split(":", 1)[1] if res else None
    order = {"TD(own)": 0, "TD(other)": 1, "TD": 2, "WIN": 3, "SPREAD": 4, "OVER": 5, "UNDER": 6}
    parts = []
    for leg in legs:
        if leg["kind"] == "TD":
            parts.append("TD" if team is None or not leg.get("team") else
                         "TD(own)" if leg["team"] == team else "TD(other)")
        elif leg["kind"] == "TOTAL":
            parts.append(leg["key"].split(":", 1)[1])
        else:
            parts.append(leg["kind"])
    return "+".join(sorted(parts, key=lambda p: order.get(p, 9)))


grade_ticket = sgp.grade_ticket
