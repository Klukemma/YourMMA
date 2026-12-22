"""Same-game tickets, v2: only confident games, the pick's side, and the
players the touchdown model rates most likely to score.

PRE-REGISTERED 2026-11-24, before any v2 ticket was built or any v2 result
computed. v1 (nfl_sgp.py, sgp-v1) stays as it is and is measured beside v2.

WHY A V2. The user builds his own two-leg tickets - a confident game's
winner plus a player the system rates very likely to score - and they land
far more often than v1's. v1 built tickets in every game, toss-ups
included, took result legs on either team, and filled slots with whatever
TD leg ranked highest even at a 22% chance, or a coin-flip total. v2 keeps
v1's ticket shapes, legs, grading, meters and the user's cap (a leg in at
most USE_CAP of a game's tickets), and narrows what may go in them:

  GAMES   only a confident game gets tickets: the pick's blend chance is
          CONFIDENT or more. Every other game shows no tickets, and why.
  RESULT  result legs only on the pick's side: the pick's WIN and the
          pick's SPREAD. Never the other team's.
  TD      only players the model rates very likely: a TD chance of
          TD_FLOOR or more (the rookie leg keeps v1's ROOKIE_FLOOR - a
          promising rookie is rarely rated that high - and must be on the
          pick's team, since its ticket pairs him with "team winning").
  SMALL   the pick's best TD scorer: the best TD leg on the pick's team if
          one clears TD_FLOOR, else the game's best that does. A team that
          wins scores more: P(TD | his team won) was 0.527 against 0.360 when
          it lost (2016-2025, the research before v1), so the pick's own
          scorer rides with the pick's WIN.
  TOTAL   unchanged from v1 (the market's no-vig side), and only where v1
          puts one: MEDIUM's third slot competes with the TD legs, LARGE's
          fourth slot is a total.

  Everything else is v1's: the build order SMALL, ROOKIE, MEDIUM, LARGE;
  each slot takes the highest-chance leg still available; one result leg,
  one total and distinct TD players per ticket; the identical-to-SMALL
  rule; a slot with nothing available leaves its ticket unbuilt, with the
  reason; voids (tie, push, did not play) and payout on the remaining legs;
  the product chance beside the measured hit rate; est. payouts from the
  consensus single prices; Stake's quoted price typed for the exact payout.

THE TWO NUMBERS, CHOSEN ON DEV ONLY. CONFIDENT and TD_FLOOR are picked from
the grids below on 2014-2019 alone, by one objective fixed here: the
highest SMALL hit rate (won / (won + lost)) among the pairs that build a
SMALL ticket in at least COVERAGE_MIN of DEV's games - so most weeks still
have a handful of tickets - ties to the larger coverage, then the lower
CONFIDENT, then the lower TD_FLOOR. Hit rate always rises as the bars rise,
so the coverage floor is what stops the choice at a usable pair. The chosen
pair is then measured, untouched, on 2020-2025 and on the current season,
and every other pair of the grid is reported beside it (report-only: it
cannot move the choice). Nothing is chosen on 2020 or later.

  CONFIDENT_GRID  0.60, 0.65, 0.70, 0.75 - the app's SOLID band starts at
                  0.65 and STRONG at 0.75.
  TD_FLOOR_GRID   0.35, 0.40, 0.45, 0.50 - 0.50 is "more likely than not".
  COVERAGE_MIN    0.25 - a SMALL ticket in a quarter of the games, about four
                  a week of a sixteen-game slate.

REPORTED BESIDE V2 (report-only): v1 on the same games; SMALL with the
game's best TD instead of the pick's team's first; and the whole grid.

Nothing here claims an edge. Narrowing to likely legs raises the hit rate
and lowers the payout; the market prices both. These are the legs the
engine rates most likely to land, not bets it rates profitable.
"""

import nfl_sgp as sgp          # v1's legs, slots, grading, meters and constants

VERSION = "sgp-v2"
CONFIDENT_GRID = (0.60, 0.65, 0.70, 0.75)
TD_FLOOR_GRID = (0.35, 0.40, 0.45, 0.50)
COVERAGE_MIN = 0.25
DEV = (2014, 2019)             # the only seasons the two numbers are chosen on
CONFIRM = (2020, 2025)
# CONFIDENT and TD_FLOOR are set from the DEV choice, once, by the backtest
# (experiments/nfl_sgp2_backtest.py --choose) and written here with the
# date they were chosen; until then v2 builds no live tickets.
# CHOSEN 2026-12-22 by experiments/sgp2_pair_test.py, on 2014-2025 (see PAIR_TEST below):
#   SMALL built in 29.1% of the 3,295 games (958 tickets), hit 45.4% (won 435, lost 523);
#   the pair it replaced, on the same games: 29.9% (984 tickets), hit 44.5% (won 438, lost 546).
CONFIDENT = 0.725
TD_FLOOR = 0.275
CHOSEN_ON = "2026-12-22"

# SWITCHED BY A TEST, AFTER THE RULE WAS FIXED (2026-12-22). The docstring
# says the two numbers are chosen on DEV alone, from the grids. The pair it
# chose (0.65, 0.45; CHOSEN 2026-11-24 by experiments/nfl_sgp2_backtest.py
# --choose) was replaced on 2026-12-22 by a pair the owner proposed, off the
# grids, after one pre-registered test (experiments/sgp2_pair_test.py: plan
# and sha256 committed before it ran, run once): the same objective, on
# 2014-2025 pooled, between the two pairs. So for the shipped pair the
# docstring's "chosen on 2014-2019 alone" and "measured untouched on
# 2020-2025" no longer hold: 2014-2025 chose it, and only the current season
# is untouched. The docstring keeps its words - they are the rule as
# registered - and PAIR_TEST, OBJECTIVE_NOW, rules()["chosen"], marks() and
# UNTOUCHED_NOTE say what chose the pair. A later --choose replaces the
# constants: set PAIR_TEST to None with it.
PAIR_TEST = {"file": "nfl/engine/experiments/sgp2_pair_test.py", "on": (2014, 2025),
             "replaced": (0.65, 0.45), "replaced_chosen_on": "2026-11-24", "decided": "2026-12-22"}

KINDS = sgp.KINDS              # v1's build order and ticket shapes, unchanged
LEGS = sgp.LEGS

# FOUND AFTER THE RULE WAS FIXED (review, 2026-11-24). The docstring says
# "Hit rate always rises as the bars rise, so the coverage floor is what
# stops the choice at a usable pair." That is a claim about the data, not a
# clause of the rule, and on DEV it does not hold at every step of the grid:
# raising one bar a grid step, the other held, lowered SMALL's hit rate at
# some steps. The choice never rested on it - the objective takes the best
# SMALL hit rate among the pairs that clear COVERAGE_MIN, whatever the
# grid's shape - so the rule keeps its words, since changing them quietly
# would undo the pre-registration. How many steps fell, and whether the
# floor did stop the choice (a pair under it hit more often), are counted by
# the backtest from its own grid (nfl_sgp2_backtest.rises, the payload's
# chosen.rises) and said by rises_note - never typed here.
RISES_CLAIM = "Hit rate always rises as the bars rise"

# FOUND AFTER THE RULE WAS FIXED (review, 2026-11-24). The two numbers are
# chosen on DEV alone and measured untouched on CONFIRM - but one clause of
# the rule's structure was motivated by data that overlaps CONFIRM: SMALL
# takes the pick's own team's scorer first because of the docstring's
# P(TD | his team won) figures, measured on SMALL_RESEARCH (the research
# before v1). So "untouched" is about the two numbers only, and for that
# clause the overlapping seasons are not a clean holdout; SMALL with the
# game's best TD (game_best_small, report-only) is the comparison that shows
# the clause's effect. UNTOUCHED_NOTE says so beside those meters.
SMALL_RESEARCH = (2016, 2025)  # the docstring's SMALL clause: the seasons of its P(TD | won) figures

# The objective in the words the payload shows beside the chosen pair.
OBJECTIVE = (f"the highest SMALL hit rate (won / (won + lost)) among the pairs that build a SMALL "
             f"ticket in at least {COVERAGE_MIN:.0%} of {DEV[0]}-{DEV[1]}'s games; ties to the larger "
             "coverage, then the lower CONFIDENT, then the lower TD_FLOOR")
NO_EDGE = ("Nothing here claims an edge. Narrowing to likely legs raises the hit rate and lowers the "
           "payout; the market prices both. These are the legs the engine rates most likely to land, "
           "not bets it rates profitable.")


def pct(x):
    """A bar in words: a whole percent when it is one, else to a tenth
    (0.65 -> "65%", 0.725 -> "72.5%")."""
    tenths = round(x * 1000)
    return f"{tenths // 10}%" if tenths % 10 == 0 else f"{tenths / 10:.1f}%"


def objective_now(test=PAIR_TEST):
    """The objective that chose the shipped pair, in words: the docstring's
    on DEV's grid, or PAIR_TEST's - the same objective between two pairs on
    its seasons."""
    if test is None:
        return OBJECTIVE
    lo, hi = test["on"]
    return (f"the higher SMALL hit rate (won / (won + lost)) on {lo}-{hi}, between this pair and the one "
            f"it replaced, among pairs that build a SMALL ticket in at least {COVERAGE_MIN:.0%} of those "
            "games; ties to the larger coverage, then the lower CONFIDENT, then the lower TD_FLOOR")


OBJECTIVE_NOW = objective_now()


def marks(current, test=PAIR_TEST):
    """Which seasons chose the shipped pair and which measure it untouched,
    as [lo, hi] lists: with PAIR_TEST, DEV and CONFIRM chose and only the
    current season is untouched; else DEV chose, CONFIRM and the current
    season are untouched."""
    cur = [[current, current]] if current is not None else []
    if test is None:
        return {"chose": [list(DEV)], "untouched": [list(CONFIRM)] + cur}
    return {"chose": [list(DEV), list(CONFIRM)], "untouched": cur}


def _span(lohi):
    return f"{lohi[0]}-{lohi[1]}" if lohi[0] != lohi[1] else str(lohi[0])


def _overlap(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if lo <= hi else None


def untouched_note(research=SMALL_RESEARCH, confirm=CONFIRM, dev=DEV, test=PAIR_TEST):
    """What "untouched" covers, from the constants: the two numbers, chosen
    on DEV alone - and where SMALL's pick's-team clause was motivated by
    seasons that overlap CONFIRM, that those seasons are not a clean holdout
    for the clause. None when they do not overlap."""
    if test is not None:
        on = test["on"]
        return (f"Untouched means the current season only: the two numbers were chosen on {_span(on)} (a "
                f"test between them and the pair first chosen on {_span(dev)} alone), so {_span(on)}'s "
                f"figures are the ones that chose them, not a holdout. SMALL's taking the pick's own team's "
                f"scorer first is a clause of the rule, motivated by a {_span(research)} statistic (how "
                "often a player scored when his team won against when it lost, the research before v1); "
                "SMALL with the game's best TD, beside it, is the comparison that shows the clause's effect.")
    both = _overlap(research, confirm)
    if both is None:
        return None
    return (f"Untouched means the two numbers: they were chosen on {_span(dev)} alone. SMALL's taking the "
            f"pick's own team's scorer first is a clause of the rule, motivated by a {_span(research)} "
            f"statistic (how often a player scored when his team won against when it lost, the research "
            f"before v1), so for that clause {_span(both)} is not a clean holdout; SMALL with the game's "
            "best TD, beside it, is the comparison that shows the clause's effect.")


UNTOUCHED_NOTE = untouched_note()


def rises_note(check):
    """The docstring's RISES_CLAIM against the DEV grid, in words, from the
    counts nfl_sgp2_backtest.rises takes off the grid: how many of its
    steps (one bar raised a grid step, the other held) fell or stayed
    level, that the choice does not rest on the claim, and whether the
    coverage floor did stop the choice. None without a check."""
    if not check or not check.get("steps"):
        return None
    dev, steps, falls, level = check["period"], check["steps"], check["falls"], check["level"]
    if not falls and not level:
        head = (f"Checked after the rule was fixed: on {dev}, SMALL's hit rate rose at every one of the "
                f"grid's {steps} steps (one bar raised a step, the other held), as the rule's words say "
                f"(\"{RISES_CLAIM}\").")
    else:
        flat = f" and stayed level at {level}" if level else ""
        head = (f"Found after the rule was fixed: the rule's words say \"{RISES_CLAIM}\", but on {dev} "
                f"SMALL's hit rate fell at {falls} of the grid's {steps} steps (one bar raised a step, the "
                f"other held){flat}. The choice does not rest on that sentence: the objective takes the best "
                f"hit rate among the pairs that clear the coverage floor ({COVERAGE_MIN:.0%}).")
    best = check.get("best_without_floor")
    if best is None:
        return head
    if check.get("floor_binds"):
        tail = (f" The floor did stop the choice: without it the best would be {best['confident']:.0%} and "
                f"{best['td_floor']:.0%}, which hit {best['hit_rate']:.1%} but was built in "
                f"{best['coverage']:.1%} of the games.")
    else:
        tail = " The floor did not stop the choice: no pair under it hit more often."
    return head + tail

# ---------------------------------------------------------------- why no ticket
#
# v1's reasons where v2 keeps v1's words (a TOTAL, the rookie's WIN); v2's
# own where the docstring narrows a slot, each with the bar it used - the
# grid's pairs are replayed side by side, so a reason names its own floor.

NOT_CHOSEN = ("v2's two numbers (CONFIDENT, TD_FLOOR) are not chosen yet "
              "(experiments/nfl_sgp2_backtest.py --choose)")
NO_PICK = "not a confident game: no chance on file for the pick"
NO_RESULT = "no result leg on the pick's side (its WIN or SPREAD) available"
NO_TOTAL = sgp.NO_TOTAL
NO_ROOKIE = (f"no rookie TD leg on the pick's team with a chance of {sgp.ROOKIE_FLOOR:.0%} or more "
             "available")
ROOKIE_IS_SMALL = (f"the only rookie TD leg on the pick's team at {sgp.ROOKIE_FLOOR:.0%} or more, with "
                   "the pick's WIN, is SMALL's ticket")
NO_ROOKIE_WIN = sgp.NO_ROOKIE_WIN


def not_confident(confident):
    """The one reason a game below the bar shows for all four tickets."""
    return f"not a confident game: the pick's chance is below {pct(confident)}"


def no_td(td_floor):
    return f"no TD leg with a chance of {pct(td_floor)} or more available"


def no_second_td(td_floor):
    return f"no TD leg with a chance of {pct(td_floor)} or more on a second player available"


def no_third(td_floor):
    return f"no TOTAL leg or TD leg with a chance of {pct(td_floor)} or more on another player available"


# ---------------------------------------------------------------- the game

def pick_of(home, away, p_home):
    """(the pick's team, the pick's blend chance) - nfl_predict's pick: the
    home side when P(home) is 0.5 or more, else the away side at 1 - it.
    (None, None) without a chance."""
    p = sgp._chance(p_home)
    if p is None:
        return None, None
    return (home, p) if p >= 0.5 else (away, 1.0 - p)


def eligible(p_pick, confident=CONFIDENT):
    """GAMES: a confident game - the pick's blend chance is `confident` or
    more. A missing chance, or a bar not chosen yet, is not confident."""
    p, bar = sgp._chance(p_pick), sgp._number(confident)
    return p is not None and bar is not None and p >= bar


def _floor_td(td_floor):
    """TD: a TD leg the model rates very likely - TD_FLOOR or more."""
    return lambda leg: sgp._is_td(leg) and leg["chance"] >= td_floor


def _rookie_td(pick_team):
    """The rookie leg: v1's ROOKIE_FLOOR, on the pick's team only."""
    return lambda leg: (sgp._is_td(leg) and bool(leg.get("rookie")) and leg.get("team") == pick_team
                        and leg["chance"] >= sgp.ROOKIE_FLOOR)


def pool(legs, pick_team, td_floor=TD_FLOOR):
    """The legs v2 may use, of a game's legs (nfl_sgp.game_legs), highest
    chance first: the pick's WIN and SPREAD (RESULT - never the other
    team's), every TOTAL (v1's), TD legs at `td_floor` or more, and rookie
    TD legs at nfl_sgp.ROOKIE_FLOOR or more on the pick's team - which only
    the ROOKIE ticket may take when they are under `td_floor`."""
    floor, rookie = _floor_td(td_floor), _rookie_td(pick_team)
    keep = []
    for leg in legs:
        if sgp._is_result(leg):
            ok = leg["team"] == pick_team
        elif sgp._is_total(leg):
            ok = True
        else:
            ok = floor(leg) or rookie(leg)
        if ok:
            keep.append(leg)
    return sgp._ranked(keep)


def _gate(pick_team, p_pick, confident, td_floor):
    """Why the game gets no tickets at all, or None when it gets them."""
    if confident is None or td_floor is None:
        return NOT_CHOSEN
    if pick_team is None or sgp._chance(p_pick) is None:
        return NO_PICK
    return None if eligible(p_pick, confident) else not_confident(confident)


# ---------------------------------------------------------------- the tickets

def _small_td(pool_, floor, pick_team):
    """SMALL's TD: the best on the pick's team clearing the floor, else the
    game's best that does."""
    return pool_.best(lambda leg: floor(leg) and leg["team"] == pick_team) or pool_.best(floor)


def _small(pool_, small, floor, pick_team, td_floor):
    return sgp._slots((_small_td(pool_, floor, pick_team), no_td(td_floor)),
                      (pool_.best(sgp._is_result), NO_RESULT))


def _rookie(pool_, small, floor, pick_team, td_floor):
    """v1's ROOKIE on the pick's team: the best rookie there at ROOKIE_FLOOR
    or more with the pick's WIN; the next one when that pair is SMALL's."""
    small_keys = None if small is None else {leg["key"] for leg in small}
    held = False
    for td in pool_.all(_rookie_td(pick_team)):
        win = pool_.find(f"WIN:{td['team']}")
        if win is not None and {td["key"], win["key"]} == small_keys:
            held = True
            continue
        if win is None or not pool_.available(win):
            return None, NO_ROOKIE_WIN
        return [td, win], None
    return None, ROOKIE_IS_SMALL if held else NO_ROOKIE


def _medium(pool_, small, floor, pick_team, td_floor):
    td = pool_.best(floor)
    return sgp._slots((td, no_td(td_floor)), (pool_.best(sgp._is_result), NO_RESULT),
                      (lambda: pool_.best(lambda leg: sgp._is_total(leg) or (
                          floor(leg) and leg["gsis_id"] != td["gsis_id"])), no_third(td_floor)))


def _large(pool_, small, floor, pick_team, td_floor):
    td = pool_.best(floor)
    return sgp._slots((td, no_td(td_floor)),
                      (lambda: pool_.best(lambda leg: floor(leg) and leg["gsis_id"] != td["gsis_id"]),
                       no_second_td(td_floor)),
                      (pool_.best(sgp._is_result), NO_RESULT), (pool_.best(sgp._is_total), NO_TOTAL))


_FILL = {"small": _small, "rookie": _rookie, "medium": _medium, "large": _large}


def build_tickets(legs, pick_team, p_pick, confident=CONFIDENT, td_floor=TD_FLOOR):
    """The game's four v2 tickets, in v1's KINDS order: a game whose pick's
    chance is under `confident` (or has none) gets four unbuilt tickets with
    one reason; a confident one builds from pool() as v1 builds - each slot
    the highest-chance leg still available (in fewer than nfl_sgp.USE_CAP of
    the tickets built so far; ties by key), SMALL's TD from the pick's team
    first, ROOKIE moved off a ticket identical to SMALL's, and a ticket with
    an empty slot unbuilt with why. Tickets are nfl_sgp's (_ticket: legs,
    product chance, est_payout), so nfl_sgp grades and meters them."""
    why = _gate(pick_team, p_pick, confident, td_floor)
    if why is not None:
        return [sgp._unbuilt(kind, why) for kind in KINDS]
    pool_, floor, small, out = sgp._Pool(pool(legs, pick_team, td_floor)), _floor_td(td_floor), None, []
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


def game_best_small(legs, pick_team, p_pick, confident=CONFIDENT, td_floor=TD_FLOOR):
    """REPORTED BESIDE V2 (report-only): SMALL with the game's best TD at
    `td_floor` or more, whichever team, instead of the pick's team's first -
    the same game gate, the same result leg. It never builds a live ticket."""
    why = _gate(pick_team, p_pick, confident, td_floor)
    if why is not None:
        return sgp._unbuilt("small", why)
    pool_ = sgp._Pool(pool(legs, pick_team, td_floor))
    chosen, reason = sgp._slots((pool_.best(_floor_td(td_floor)), no_td(td_floor)),
                                (pool_.best(sgp._is_result), NO_RESULT))
    return sgp._unbuilt("small", reason) if chosen is None else sgp._ticket("small", chosen)


# ---------------------------------------------------------------- the rule's words

def rules(confident=CONFIDENT, td_floor=TD_FLOOR):
    """The docstring's narrowing in the words the app can show beside v2's
    tickets, each number from the constants (None until they are chosen)."""
    if confident is None or td_floor is None:
        return None
    return {
        "games": (f"only a confident game gets tickets: the pick's chance is {pct(confident)} or more; "
                  "every other game shows no tickets, and why"),
        "result": "result legs only on the pick's side: the pick's WIN and the pick's SPREAD",
        "td": (f"only players the model rates very likely: a TD chance of {pct(td_floor)} or more (the "
               f"rookie leg keeps v1's {sgp.ROOKIE_FLOOR:.0%} and must be on the pick's team)"),
        "small": (f"the pick's best TD scorer: the best TD leg on the pick's team at {pct(td_floor)} or "
                  "more, else the game's best that clears it, + the best result leg on the pick's side"),
        "total": ("unchanged from v1 (the market's no-vig side): MEDIUM's third slot competes with the "
                  "TD legs, LARGE's fourth slot is a total"),
        "chosen": chosen_words(confident, td_floor),
    }


def chosen_words(confident, td_floor, test=PAIR_TEST):
    """How the pair was chosen, in the app's words, from the constants."""
    if test is None or (confident, td_floor) == tuple(test["replaced"]):
        return (f"{pct(confident)} and {pct(td_floor)} were chosen on {DEV[0]}-{DEV[1]} only, by "
                f"{OBJECTIVE}; measured untouched on {CONFIRM[0]}-{CONFIRM[1]} and the current season")
    old_c, old_t = test["replaced"]
    return (f"{pct(confident)} and {pct(td_floor)} replaced {pct(old_c)} and {pct(old_t)} (chosen on "
            f"{DEV[0]}-{DEV[1]} only) on {test['decided']}, after a test written down before it ran: "
            f"{objective_now(test)}; measured untouched on the current season")


def ticket_rules(td_floor=TD_FLOOR):
    """Each ticket's slots in v2's words, as nfl_sgp.TICKET_RULES gives v1's:
    v1's shapes with the docstring's narrowing - TD legs at `td_floor` or
    more, the result leg on the pick's side, the rookie on the pick's team
    with the pick's WIN, SMALL's TD from the pick's team first. None until
    the floor is chosen."""
    if td_floor is None:
        return None
    td = f"the best TD at {pct(td_floor)} or more"
    result = "the best result leg on the pick's side (its WIN or SPREAD)"
    return {
        "small": (f"the pick's best TD scorer - the best TD at {pct(td_floor)} or more on the pick's team, "
                  f"else the game's best at {pct(td_floor)} or more - + {result}"),
        "rookie": (f"the best rookie TD on the pick's team with a chance of {sgp.ROOKIE_FLOOR:.0%} or more + "
                   "the pick's WIN"),
        "medium": (f"{td} + {result} + the best of the TOTAL legs and the TD legs at {pct(td_floor)} or more "
                   "on other players"),
        "large": (f"{td} + the next-best TD at {pct(td_floor)} or more (another player) + {result} + the "
                  "best TOTAL leg"),
    }


# Grading is v1's, unchanged (the docstring: "voids (tie, push, did not
# play) and payout on the remaining legs"), so a logged v2 ticket is graded
# by nfl_sgp.grade_ticket under its own version's name.
grade_ticket = sgp.grade_ticket
summarise = sgp.summarise
