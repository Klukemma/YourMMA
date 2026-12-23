"""Build the JSON the phone app reads.

The engine is Python and runs in CI; the app is static files on a phone. The
only thing that crosses between them is this. Every payload here is built by a
pure function so it can be tested without running the twenty-minute pipeline,
and every one carries the caveats the numbers need - a probability shown on a
phone with no context is how a -1.8% ROI gets mistaken for an edge.

WHAT IS DELIBERATELY EXPORTED ALONGSIDE THE NUMBERS. Each payload names how it
was measured and what it is worth out of sample. The app is a place those
sentences are read, not a place they are dropped: the whole reason this project
found its leaks was that someone kept asking what a number actually meant.
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 3

# Sits beside every model probability shown in the app.
# The return figures in these two caveats are READ, not typed: they come from
# experiments/strategies.json, the file the Record tab shows. Typed by hand
# they had drifted - the card said -1.8% (one year's figure) where the
# confirm period's measured return is -0.2%, so two screens of one app
# disagreed. Missing file, missing figure: never a stale literal.
STRATEGIES = Path(__file__).resolve().parent / "experiments" / "strategies.json"


def _measured():
    try:
        return json.loads(STRATEGIES.read_text())
    except (OSError, ValueError):
        return {}


def _signed_pct(x):
    return f"{'+' if x >= 0 else '-'}{abs(x) * 100:.1f}%"


def model_caveat(measured=None):
    m = _measured() if measured is None else measured
    row = next((r for r in m.get("strategies", []) if r.get("label") == "MODEL"), None)
    text = "Walk-forward accuracy 61.7%, AUC 0.66."
    if row and row.get("roi") is not None and row.get("bets"):
        text += (f" Flat-stake ROI on the confirm period ({m.get('confirm_from', 2020)} onward, "
                 f"{row['bets']:,} priced bets) is {_signed_pct(row['roi'])}")
        if row.get("roi_low") is not None and row.get("roi_high") is not None:
            text += f", somewhere between {_signed_pct(row['roi_low'])} and {_signed_pct(row['roi_high'])}"
        text += "."
    return text + " Treat a pick as an opinion, not an edge."


def parlay_caveat(measured=None):
    m = _measured() if measured is None else measured
    row = next((r for r in m.get("parlays", []) if r.get("label") == "3 legs"), None)
    text = ("Combined probability multiplies the legs, which assumes the fights are "
            "independent; they are not quite.")
    if row and row.get("roi") is not None and row.get("parlays"):
        text += (f" Backtested on the confirm period, 3-leg parlays returned "
                 f"{_signed_pct(row['roi'])} over {row['parlays']:,} parlays - promising but about "
                 "1.5 standard deviations, and those parlays share legs, so this is NOT "
                 "an established edge.")
    return text


MODEL_CAVEAT = model_caveat()

ROUND_CHART_TEST = Path(__file__).resolve().parent / "experiments" / "round_chart_test.json"


def simulation_caveat(measured=None):
    """The simulation's caveat. Its finish share against the real one is
    READ from experiments/round_chart_test.json (the simulator replayed on
    the bouts it could simulate, D1-11), never typed; without that file the
    caveat says it is not measured."""
    if measured is None:
        try:
            measured = json.loads(ROUND_CHART_TEST.read_text())
        except (OSError, ValueError):
            measured = {}
    text = ("20,000 simulations from both fighters' measured rates. As a winner picker it is "
            "weaker than the model (fight_report.py), so the model's probability is the headline; "
            "its method split is a second opinion beside the finish bar, and the round chart is "
            "built from the finish bar, not from it.")
    sim = (measured or {}).get("simulator") or {}
    try:
        n, made, real = int(sim["bouts"]), float(sim["finish_share_simulated"]), float(sim["finish_share_actual"])
    except (KeyError, TypeError, ValueError):
        return text + " Its finish share is not measured on this build."
    lean = (" - read its DEC as firmer than it says." if made > real + 0.005 else
            " - read its DEC as softer than it says." if made < real - 0.005 else ".")
    return text + (f" Replayed on {n:,} bouts since {min((measured.get('by_year') or {'2016': 0}))}, "
                   f"it finished {made:.0%} of them where {real:.0%} were finished{lean}")


SIMULATION_CAVEAT = simulation_caveat()

FLAG_CAVEAT = (
    "A second model, fitted only on bets that had already settled, guessing "
    "whether each pick is wrong. Its flags score about 0.70 where 0.5 is a "
    "coin toss - real, not decisive. Most of what it reads is the gap between "
    "this model and the market, so a fight nobody has priced cannot be "
    "scored and is shown as such rather than assumed safe."
)

INTEL_CAVEAT = (
    "Sourced news gathered before the bell - injuries, late replacements, a "
    "change of camp - about things the model cannot read from a record. NONE "
    "OF IT MOVES THE PREDICTION. The one soft factor we could label at scale, "
    "298 late replacements from Wikipedia, measured -3.5% against the model "
    "and -4.4% against the blend with both intervals spanning zero, needing "
    "roughly 1,800 labels to resolve. So this is shown beside the number, not "
    "folded into it: it tells you why a fight might not go the way the model "
    "thinks, and leaves the number something that was actually measured."
)

PARLAY_CAVEAT = parlay_caveat()

# WHAT THE GAP BETWEEN THE MODEL AND THE MARKET HAS BEEN WORTH, measured by
# experiments/edge_side.py and READ from the file it writes, like the
# strategies' returns above: a missing file is a missing figure with its
# reason, never a literal typed here or in the app.
EDGE_MEASURED = Path(__file__).resolve().parent / "experiments" / "edge_side.json"


def load_edge_measured(path=None):
    try:
        return json.loads(Path(path or EDGE_MEASURED).read_text())
    except (OSError, ValueError):
        return None


def _gap_words(block):
    """A won-minus-forecast difference in words: "11.6 points below (9.9 to
    13.1 below)", "0.9 points below (2.4 below to 0.7 above)"."""
    def side(x):
        return "below" if x < 0 else "above"

    def pts(x):
        return f"{abs(x) * 100:.1f}"
    text = f"{pts(block['mean'])} points {side(block['mean'])}"
    low, high = block.get("low"), block.get("high")
    if low is None or high is None:
        return text
    near, far = sorted((low, high), key=abs)
    if side(low) == side(high):
        return text + f" ({pts(near)} to {pts(far)} {side(low)})"
    return text + f" ({pts(low)} {side(low)} to {pts(high)} {side(high)})"


def edge_evidence(measured):
    """edge_side.json's figures for the card, or None beside the reason
    (`reason`) when the measurement is not on file or is incomplete."""
    above = (measured or {}).get("model_above_market") or {}
    vs_model, vs_market = above.get("vs_model") or {}, above.get("vs_market") or {}
    needed = (above.get("won"), above.get("model"), above.get("market"),
              vs_model.get("mean"), vs_market.get("mean"))
    if not measured or any(v is None for v in needed):
        return {"fights": None, "reason": (
            "not measured: experiments/edge_side.json is missing or incomplete "
            "(python engine/experiments/edge_side.py writes it)")}
    against = measured.get("against_favourite") or {}
    return _clean_tree({
        "fights": measured.get("fights"), "events": measured.get("events"),
        "first": measured.get("first"), "last": measured.get("last"),
        "won": above["won"], "model": above["model"], "market": above["market"],
        "vs_model": {k: vs_model.get(k) for k in ("mean", "low", "high")},
        "vs_market": {k: vs_market.get(k) for k in ("mean", "low", "high")},
        "against_favourite": {"fights": against.get("fights"), "won": against.get("won")},
        "source": measured.get("source"), "set": measured.get("set"),
        "interval": measured.get("interval"), "generated": measured.get("generated"),
        "reason": None})


def edge_caveat(measured):
    """Beside the edge: what it is (the model's opinion, not betting value)
    and, from edge_side.json, what it has been worth."""
    text = ("Edge is the model's own chance minus the market's (the price with "
            "the bookmaker's cut removed). It is the model's opinion, not betting "
            "value.")
    ev = edge_evidence(measured)
    if ev.get("fights") is None:
        return text + " What that gap has been worth is " + ev["reason"] + "."

    years = (f", {str(ev['first'])[:4]}-{str(ev['last'])[:4]}"
             if ev.get("first") and ev.get("last") else "")
    nearer = ("market's" if abs(ev["vs_market"]["mean"]) < abs(ev["vs_model"]["mean"])
              else "model's")
    text += (f" Walk-forward on {ev['fights']:,} priced fights{years}, against the "
             f"closing line: on the side the model rated above the market, fighters "
             f"won {ev['won'] * 100:.1f}%, {_gap_words(ev['vs_model'])} the model's "
             f"chance and {_gap_words(ev['vs_market'])} the market's. The {nearer} "
             f"number was the nearer.")
    fav = ev.get("against_favourite") or {}
    if fav.get("fights") and fav.get("won") is not None:
        text += (f" Where the model's pick was the market's underdog, it won "
                 f"{fav['won'] * 100:.1f}% of {fav['fights']:,} fights.")
    return text


def model_minus_market(fight):
    """The pick's model-alone chance minus the market's de-vigged chance, or
    None without both: the gap the two rows above it show, and what
    edge_side.py measured. Not `edge`, which is taken against the price's
    implied chance with the bookmaker's cut left in."""
    model, market = _clean(fight.get("win_prob_model")), _clean(fight.get("market_prob"))
    if model is None or market is None:
        return None
    return _clean(model - market)


# A bout the model refused is shown with the market's own chance for each
# side: the price on file for it, through market_blend.devig - the one de-vig
# rule the blend and failure_model use. Labelled as the market's, never the
# model's: it is not a pick, it is never graded and never in a parlay.
MARKET_ONLY_CAVEAT = (
    "A bout the model refused - a fighter it has no data on, or no row it can "
    "build for the bout - "
    "shows the market's chance for each side instead: the betting price on "
    "file with the bookmaker's cut removed, the same rule the picks are "
    "blended with. It is the market's number, not the model's: not a pick, "
    "never graded, never in a parlay.")


def _record_price(record):
    """(best American price, its book, when it was seen) of one matcher
    record (predict_card.match_fighter_to_odds), or Nones."""
    if not isinstance(record, dict):
        return None, None, None
    price = _american_int(record.get("best_odds"))
    book = next((o.get("book") for o in record.get("odds") or []
                 if isinstance(o, dict) and _american_int(o.get("odds")) == price), None)
    return price, book, record.get("cached_at")


def _named_in(reason, names):
    return [n for n in names if n and reason and str(n) in str(reason)]


def skipped_market(red, blue, red_odds=None, blue_odds=None, unmeasured=None,
                   reason=None):
    """The market's chance for each side of a refused bout, or None beside
    the reason (`missing_reason`).

    `red_odds` / `blue_odds` are the matcher records the card's own fights
    are priced from (match_fighter_to_odds over the card's odds); both must
    come from one bout on file - each names the other as its opponent - or
    neither is used, because a wrong price is worse than none. `unmeasured`
    names the fighter(s) the model has no data on; absent, it is read off
    the refusal's `reason` (a corner whose name it quotes)."""
    from name_resolution import norm_name
    names = (list(unmeasured) if unmeasured is not None
             else _named_in(reason, (red, blue)))
    who = " and ".join(str(n) for n in names)
    out = {
        "source": "market only",
        "label": (f"Market only: the model has no data on {who}." if who else
                  "Market only: the model made no prediction for this bout."),
        "unmeasured": names,
        "red_prob": None, "blue_prob": None,
        "red_odds": None, "blue_odds": None, "red_book": None, "blue_book": None,
        "seen": None, "margin": None,
        "graded": False, "in_parlays": False,
        "missing_reason": None,
    }
    red_price, red_book, red_seen = _record_price(red_odds)
    blue_price, blue_book, blue_seen = _record_price(blue_odds)
    out.update({"red_odds": red_price, "blue_odds": blue_price,
                "red_book": red_book, "blue_book": blue_book,
                "seen": red_seen or blue_seen})
    unpriced = [n for n, p in ((red, red_price), (blue, blue_price)) if p is None]
    if len(unpriced) == 2:
        out["missing_reason"] = "no price on file for this bout"
        return out
    if unpriced:
        out["missing_reason"] = (f"no price on file for {unpriced[0]}, and one side's "
                                 "price cannot take the bookmaker's cut out")
        return out
    sides = [norm_name(red_odds.get("name")), norm_name(red_odds.get("opponent")),
             norm_name(blue_odds.get("name")), norm_name(blue_odds.get("opponent"))]
    if not all(sides) or sides[1] != sides[2] or sides[3] != sides[0]:
        out.update({"red_odds": None, "blue_odds": None, "red_book": None,
                    "blue_book": None, "seen": None,
                    "missing_reason": "the two prices on file are not from one bout, "
                                      "so neither is shown"})
        return out
    import market_blend
    p_red = market_blend.devig(red_price, blue_price)
    total = (market_blend.implied_probability(red_price)
             + market_blend.implied_probability(blue_price))
    out["margin"] = _clean(total - 1.0)
    if p_red is None:
        out["missing_reason"] = (
            f"the pair implies a bookmaker's margin over "
            f"{market_blend.MAX_MARGIN:.0%}: a stale or mistyped line, not a market view")
        return out
    out["red_prob"], out["blue_prob"] = _clean(p_red), _clean(1.0 - p_red)
    return out


def _skipped_payload(s):
    # A reader's aid: a failure here must never cost the card, so it is a
    # missing number with its reason.
    try:
        market = skipped_market(s.get("red"), s.get("blue"), s.get("red_odds"),
                                s.get("blue_odds"), s.get("unmeasured"), s.get("reason"))
    except Exception as err:                                   # noqa: BLE001
        market = {"source": "market only", "label": "Market only.",
                  "red_prob": None, "blue_prob": None, "graded": False,
                  "in_parlays": False,
                  "missing_reason": f"not computed on this run ({type(err).__name__})"}
    return {"fight": s.get("fight"), "reason": s.get("reason"),
            "red": s.get("red"), "blue": s.get("blue"),
            "red_form": _form_payload(s.get("red_form")),
            "blue_form": _form_payload(s.get("blue_form")),
            "market": market}


def _clean(value):
    """JSON has no NaN. A missing number must read as missing, never as 0."""
    if value is None:
        return None
    if isinstance(value, (bool, str)):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number) or math.isinf(number):
        return None
    # Rounded because this ships to a phone over mobile data and the sixth
    # decimal place of a strikes-per-minute rate is noise in the twelfth
    # significant figure of a float, not information. Six places keeps every
    # rate here well inside its own measurement error.
    return round(number, 6)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _method_probs(probs):
    """KO/TKO, Submission and Decision, or None if the model had no view."""
    if not probs:
        return None
    out = {k: _clean(v) for k, v in probs.items()}
    return out if any(v is not None for v in out.values()) else None


def _intel_payload(records):
    """Observations for one fight, or an empty list.

    `applies` is carried through rather than dropped so the app can never
    present a note as though it moved the prediction. If a weight is ever
    fitted, the flag changes here and the app can start saying so - until
    then every one of these is false and the app should say "not priced in".
    """
    out = []
    for record in records or []:
        out.append({
            "fighter": record.get("fighter"),
            "kind": record.get("kind"),
            "confidence": record.get("confidence"),
            "note": record.get("note"),
            "source": record.get("source"),
            "gathered": record.get("gathered"),
            "applies": bool(record.get("applies")),
            **({"replaced_opponent": record["replaced_opponent"]}
               if record.get("replaced_opponent") else {}),
        })
    return out


_RESULTS = ("W", "L", "D", "NC")


def _form_payload(form):
    """A fighter's pro record and last five (fighter_form.form), checked.

    None stays None - the app shows no record rather than an invented 0-0.
    A result outside W/L/D/NC, or a count that is not a whole number, means
    the producer is broken, and the whole record is dropped rather than
    shown half-right.
    """
    if not form:
        return None
    rec = form.get("record") or {}
    try:
        record = {k: int(rec[k]) for k in ("wins", "losses", "draws", "nc")}
    except (KeyError, TypeError, ValueError):
        return None
    last = []
    for bout in (form.get("last5") or [])[:5]:
        if bout.get("result") not in _RESULTS:
            return None
        last.append({"result": bout["result"],
                     "code": str(bout.get("code") or "??")[:3],
                     "date": bout.get("date"),
                     "opponent": bout.get("opponent"),
                     "event": bout.get("event"),
                     "method": bout.get("method")})
    return {"record": record, "last5": last,
            "source": form.get("source"),
            "verified": bool(form.get("verified")),
            "as_of": form.get("as_of")}


def _american_int(price):
    """An American price as a whole number, or None when there is none."""
    try:
        value = float(price)
    except (TypeError, ValueError):
        return None
    return int(round(value)) if math.isfinite(value) and value != 0 else None


def _decimal(price):
    import parlay_profiles as pp
    return pp.decimal_from_american(price)


# What load_parlay_profiles() reads when the caller does not say.
_ON_DISK = object()


def card_payload(event_name, event_date, fights, skipped=(), parlays=None,
                 dataset_end=None, trained_on=None, parlay_profiles=None,
                 profiles_measured=_ON_DISK, edge_measured=_ON_DISK):
    """The card: one entry per fight, with the model and the simulation.

    `fights` entries carry whatever the pipeline has; anything absent comes out
    as null rather than as a confident zero. A fight the model refused belongs
    in `skipped` and keeps its reason, because "no data" is an answer the app
    has to be able to show; with its two matcher records (`red_odds`,
    `blue_odds`) and `unmeasured` it also carries the market's chance for
    each side (skipped_market).

    `parlay_profiles` is parlay_profiles_payload's three tickets, and
    `profiles_measured` the backtest they are read against (by default
    experiments/parlay_profiles.json; None when it has not been run), which
    the caveat beside them quotes. `edge_measured` is what the gap between
    the model and the market has been worth (by default
    experiments/edge_side.json; None when it has not been run), which the
    edge's caveat quotes.
    """
    measured_pp = (load_parlay_profiles() if profiles_measured is _ON_DISK
                   else profiles_measured)
    measured_edge = (load_edge_measured() if edge_measured is _ON_DISK
                     else edge_measured)
    out = []
    for fight in fights:
        simulation = fight.get("simulation")
        out.append({
            "number": fight.get("number"),
            "red": fight.get("red"),
            "blue": fight.get("blue"),
            "pick": fight.get("pick"),
            "win_prob": _clean(fight.get("win_prob")),
            # The model without the closing line, and the line itself. The
            # headline is blended and is what gets graded; these two are what
            # the edge is made of and are kept so a reader can see how much of
            # the prediction is the market.
            "win_prob_model": _clean(fight.get("win_prob_model")),
            "market_prob": _clean(fight.get("market_prob")),
            "confidence": _clean(fight.get("confidence")),
            "method": fight.get("method"),
            "method_prob": _clean(fight.get("method_prob")),
            # The whole distribution, not just its argmax. The top class on
            # its own is the least defensible thing this model produces:
            # walk-forward on the confirm period it is right 47.2% of the
            # time, where saying "Decision" every time is right 49.4%. What
            # the model is actually worth is the shape - it finds 53% of the
            # finishes at 58% precision, which a single word cannot carry.
            "method_probs": _method_probs(fight.get("method_probs")),
            # The binary, calibrated, plus what it was before the correction.
            # The app leads with the first and explains itself with the pair.
            "p_finish": _clean(fight.get("p_finish")),
            "p_finish_raw": _clean(fight.get("p_finish_raw")),
            # D1-11: the round chart, built from p_finish so the two agree
            # (round_chart.py); None keeps the simulation's chart.
            "round_chart": round_chart_payload(fight.get("round_chart")),
            "round": fight.get("round"),
            "recommendation": fight.get("recommendation"),
            "parlay_tier": fight.get("parlay_tier"),
            "odds": fight.get("odds"),
            # BOTH SIDES' PRICES, and where and when each was seen. A parlay
            # leg can be either corner, so the pick's price alone cannot
            # build one; and a multiplier is only as good as the line it was
            # read from, which is the best price on file across the books -
            # the book and the time say which, and that one book may pay less.
            "odds_other": _american_int(fight.get("odds_other")),
            "decimal": _clean(_decimal(fight.get("odds"))),
            "decimal_other": _clean(_decimal(fight.get("odds_other"))),
            "book": fight.get("book"),
            "book_other": fight.get("book_other"),
            "odds_seen": fight.get("odds_seen"),
            "odds_other_seen": fight.get("odds_other_seen"),
            "edge": _clean(fight.get("edge")),
            # What the app shows as the edge: the two rows it sits under,
            # model alone minus market, both margin-free. Labelled the
            # model's opinion, with caveats["edge"] beside it.
            "model_minus_market": model_minus_market(fight),
            # The second layer. Absent, never 0.5, when it could not run: the
            # app must be able to tell a safe-looking pick from an unscored one.
            "p_fail": _clean(fight.get("p_fail")),
            "rounds_scheduled": fight.get("rounds_scheduled"),
            "title_fight": bool(fight.get("title_fight")),
            "simulation": _simulation_payload(simulation),
            # WHAT THE MODEL CANNOT SEE. Sourced observations gathered before
            # the bell - an injury, a late replacement, a new camp. They carry
            # `applies: false` because no weight is fitted for any kind, so
            # NONE of this has moved win_prob by a single point. It is shown
            # beside the number rather than folded into it, which is the
            # honest version of soft information: the reader is told why a
            # fight might not go the way the model thinks, and the number
            # stays something that was actually measured.
            "intel": _intel_payload(fight.get("intel")),
            # Each fighter's pro record and last five results, newest first
            # (fighter_form.py): for the reader, beside the name. Not a model
            # input, and only bouts dated before the card.
            "red_form": _form_payload(fight.get("red_form")),
            "blue_form": _form_payload(fight.get("blue_form")),
        })
    return {
        "schema": SCHEMA_VERSION,
        "generated": _now(),
        "event": {"name": event_name, "date": event_date},
        "dataset_end": dataset_end,
        "sources": sources(),
        "trained_on": trained_on,
        "fights": out,
        # A refused bout keeps its reason and both records, and carries the
        # market's own chance for each side (skipped_market), labelled as
        # the market's - it is not a pick and never graded.
        "skipped": [_skipped_payload(s) for s in skipped],
        "edge_evidence": edge_evidence(measured_edge),
        "caveats": {"model": model_caveat(), "simulation": SIMULATION_CAVEAT,
                    "parlay": parlay_caveat(), "flag": FLAG_CAVEAT,
                    "intel": INTEL_CAVEAT,
                    "edge": edge_caveat(measured_edge),
                    "market_only": MARKET_ONLY_CAVEAT,
                    "parlay_profiles": parlay_profiles_caveat(measured_pp),
                    # The backtest's own caveats, carried whole: a caveat is
                    # never dropped on the way to the phone.
                    "parlay_profiles_notes": [str(c) for c in
                                              (measured_pp or {}).get("caveats") or []]},
        "parlays": parlays or [],
        "parlay_profiles": parlay_profiles or [],
    }


def sources(cache=None):
    """F1-16: the card's inputs - when each was last fetched, and how old it
    may be before the app says so (when the card is within two days)."""
    import odds_cache
    if cache is None:
        try:
            cache = odds_cache.load()
        except Exception:      # an unreadable cache: no time, said as such
            cache = {}
    t = [f["at"] for f in cache.get("fetches") or [] if f.get("status") == 200 and f.get("at")]
    at = max(t) if t else None
    return [{"name": "The books' prices", "at": at, "limit_h": odds_cache.STALE_AFTER_DAYS * 24,
             "why": None if at else "none bought yet"}]


def round_chart_payload(chart):
    """{"by_round", "distance", "source"} with clean numbers, or None."""
    if not chart or not chart.get("by_round"):
        return None
    rounds = [_clean(v) for v in chart["by_round"]]
    distance = _clean(chart.get("distance"))
    if distance is None or any(v is None for v in rounds):
        return None
    return {"by_round": rounds, "distance": distance, "source": chart.get("source")}


def _simulation_payload(summary):
    if not summary:
        return None
    return {
        "red_win": _clean(summary.get("red_win")),
        "blue_win": _clean(summary.get("blue_win")),
        "draw": _clean(summary.get("draw")),
        "standard_error": _clean(summary.get("win_se")),
        "ko": _clean(summary.get("ko")),
        "sub": _clean(summary.get("sub")),
        "decision": _clean(summary.get("decision")),
        "finish_by_round": [_clean(p) for p in
                            summary.get("finish_by_round", [])],
        "decision_share": _clean(summary.get("decision_share")),
        "mean_seconds": _clean(summary.get("mean_seconds")),
        "median_seconds": _clean(summary.get("median_seconds")),
        # Which rates had to be assumed. A confident distribution resting on
        # league averages is the one thing a reader must be able to see.
        "assumed": sorted(set(summary.get("imputed_red", []))
                          | set(summary.get("imputed_blue", []))),
        "simulations": summary.get("simulations"),
    }


def american(p):
    """A probability as the American price that breaks even on it."""
    if p is None or not 0 < p < 1:
        return None
    return -int(round(100 * p / (1 - p))) if p >= 0.5 else int(round(100 * (1 - p) / p))


def parlay_payload(candidates):
    """The suggested parlays, with the combined probability spelled out."""
    legs = [{"fight": c.get("matchup"), "pick": c.get("pick"),
             "prob": _clean(c.get("prob")), "tier": c.get("tier")}
            for c in candidates]
    out = []
    for size in (2, 3, 4):
        if len(legs) < size:
            continue
        chosen = legs[:size]
        combined = 1.0
        for leg in chosen:
            if leg["prob"] is None:
                combined = None
                break
            combined *= leg["prob"]
        out.append({
            "legs": chosen,
            "combined_prob": _clean(None if combined is None else round(combined, 6)),
            # What the bookmaker would have to pay for this to break even, as
            # an American price: a parlay more likely than not is a favourite
            # (-141 at 58%), not "+71", which no book would print.
            "fair_odds": american(combined),
        })
    return out


# ------------------------------------------------------------ parlay profiles
# Three tickets a card - about 5x, about 10x, 50-100x - built by
# parlay_profiles.build, the function the 3-year backtest scored, so what the
# phone shows is what was measured. The record beside each ticket is READ
# from the backtest's file, never typed; with no file the ticket says "not
# measured yet" and is built by the profile named for its band.
PARLAY_PROFILES = Path(__file__).resolve().parent / "experiments" / "parlay_profiles.json"


def load_parlay_profiles(path=None):
    """The backtest (engineer A's experiments/parlay_profiles.json), or None
    when it has not been run or cannot be read."""
    try:
        data = json.loads(Path(path or PARLAY_PROFILES).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def shipped_rule(measured, band):
    """The rule that builds `band`'s ticket live: "mixed_else@<band>" where
    the pre-registered rule in the backtest shipped the mixed profile there -
    mixed, with the named profile standing in on a card where mixed builds no
    ticket (that fallback was added after the first run; the backtest
    measures the combined procedure under this name) - and the named profile
    otherwise, including when there is no backtest at all, or it names
    anything but the two choices the rule allows."""
    ship = ((measured or {}).get("ship") or {}).get(band)
    return f"mixed_else@{band}" if ship == "mixed" else band


def _summary(measured, period, rule):
    if not measured:
        return None
    s = ((measured.get("results") or {}).get(period) or {}).get(rule)
    return s if isinstance(s, dict) else None


def _whole_pct(x):
    return f"{'+' if x >= 0 else '-'}{abs(x) * 100:.0f}%"


def _band_text(band):
    lo, hi = band
    return f"{lo:g}-{hi:g}x"


def _x(m):
    return f"x{m:.2f}" if m < 10 else f"x{m:.1f}"


def _multiplier_spread(measured, period, rule):
    """What `rule`'s tickets paid in `period` - the multiplier each settled
    ticket carried, {"median", "min", "max"} - from the backtest's
    "multipliers" block; None when the file carries none for it, so a band
    is never quoted for a payout the tickets did not have."""
    m = (((measured or {}).get("multipliers") or {}).get(period) or {}).get(rule)
    if not isinstance(m, dict):
        return None
    try:
        out = {k: float(m[k]) for k in ("median", "min", "max")}
    except (KeyError, TypeError, ValueError):
        return None
    return out if all(math.isfinite(v) for v in out.values()) else None


def parlay_profiles_caveat(measured):
    """The paragraph beside the three tickets, built from the backtest's own
    numbers. With no backtest it says so instead of quoting any."""
    import parlay_profiles as pp
    text = ("The market is hard to beat in MMA, and a parlay pays the bookmaker's "
            "margin once for every leg. These are the likeliest tickets that reach "
            "each payout, not bets expected to profit.")
    window = ((measured or {}).get("results") or {}).get("window")
    if window:
        start, end = ((measured.get("periods") or {}).get("window") or [None, None])[:2]
        parts = []
        for band in pp.ORDER:
            rule = shipped_rule(measured, band)
            s = _summary(measured, "window", rule)
            name = pp.PROFILES[band]["target"] + (
                f" (mixed, else {pp.PROFILES[band]['label'].lower()})" if rule != band else "")
            # Absent from the file is not the same as measured at zero: only
            # a rule the backtest ran and that built nothing "built no ticket".
            if s is None or s.get("tickets") is None:
                parts.append(f"{name}: not measured")
                continue
            if not s["tickets"]:
                parts.append(f"{name}: no ticket was built")
                continue
            part = f"{name}: {s['tickets']:,} tickets, {s.get('wins', 0):,} won"
            if s.get("roi") is not None:
                part += f", {_whole_pct(s['roi'])} a ticket"
                if s.get("roi_low") is not None and s.get("roi_high") is not None:
                    part += f" ({_whole_pct(s['roi_low'])} to {_whole_pct(s['roi_high'])})"
            spread = _multiplier_spread(measured, "window", rule)
            if spread:
                part += (f", paying {_x(spread['median'])} at the median "
                         f"({_x(spread['min'])} to {_x(spread['max'])})")
            parts.append(part)
        text += (f" Backtested point in time, one ticket a card, from {start} to {end}: "
                 + "; ".join(parts) + ".")
        top = _summary(measured, "window", shipped_rule(measured, "risk_lover")) or {}
        if top.get("tickets"):
            text += (f" A {pp.PROFILES['risk_lover']['target']} ticket landed "
                     f"{top.get('wins', 0):,} time{'' if top.get('wins') == 1 else 's'} "
                     f"in {top['tickets']:,}.")
        spans = [s for s in (_summary(measured, "window", shipped_rule(measured, b))
                             for b in pp.ORDER)
                 if s and s.get("roi_low") is not None and s.get("roi_high") is not None
                 and s["roi_low"] < 0 < s["roi_high"]]
        if spans:
            text += " An interval that spans zero is no evidence of an edge."
    else:
        text += (" Not measured yet: the backtest these tickets are scored by "
                 "(experiments/parlay_profiles.py) has not been run, so no record is shown.")
    text += (" Multipliers use the best price seen across the books on file, so one book "
             "may pay less than shown. Method props (KO, submission) are not priced live: "
             "every leg is a moneyline, and a finishing route is the reason, not the bet. "
             "Combined chances multiply the legs, which assumes the fights are independent.")
    return text


def _number(x):
    try:
        value = float(x)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _card_legs(fights, archive, event_date):
    """parlay_profiles.fight_legs over every card fight with a model
    probability and both prices, plus each side's American price as quoted
    (so the app never shows a price rebuilt from a rounded decimal)."""
    import parlay_profiles as pp
    legs, quoted, priced = [], {}, 0
    for f in fights or []:
        red, blue, pick = f.get("red"), f.get("blue"), f.get("pick")
        if not red or not blue or pick not in (red, blue):
            continue
        p_pick_model = _number(f.get("win_prob_model"))
        odds_pick, odds_other = _american_int(f.get("odds")), _american_int(f.get("odds_other"))
        dec_pick, dec_other = pp.decimal_from_american(odds_pick), pp.decimal_from_american(odds_other)
        if p_pick_model is None or dec_pick is None or dec_other is None:
            continue
        red_picked = pick == red
        p_pick_blend = _number(f.get("win_prob"))
        key = f"{event_date}|{red}|{blue}"
        fight = {
            "key": key, "date": event_date, "number": f.get("number"),
            "red": red, "blue": blue,
            # Both probabilities arrive for the PICK; the legs want red's.
            "p_model": p_pick_model if red_picked else 1.0 - p_pick_model,
            "p_blend": (None if p_pick_blend is None
                        else p_pick_blend if red_picked else 1.0 - p_pick_blend),
            "dec_red": dec_pick if red_picked else dec_other,
            "dec_blue": dec_other if red_picked else dec_pick,
        }
        if archive is not None and event_date:
            # Strictly before the card: the reason may only quote bouts that
            # had already happened, as the backtest's did.
            fight["facts"] = {"red": pp.facts(archive, red, event_date),
                              "blue": pp.facts(archive, blue, event_date)}
        fight_legs = pp.fight_legs(fight)
        if not fight_legs:
            continue
        priced += 1
        quoted[(key, "red")] = odds_pick if red_picked else odds_other
        quoted[(key, "blue")] = odds_other if red_picked else odds_pick
        legs.extend(fight_legs)
    return legs, quoted, priced


def _leg_payload(leg, quoted):
    import parlay_profiles as pp
    red = leg["pick"] if leg["side"] == "red" else leg["opponent"]
    blue = leg["opponent"] if leg["side"] == "red" else leg["pick"]
    return {
        "number": leg.get("number"),
        "fight": f"{red} vs {blue}",
        "red": red, "blue": blue,
        "corner": leg["side"],
        "pick": leg["pick"], "opponent": leg["opponent"],
        "side": ("favourite" if leg["favourite"] else "underdog") if leg["p_market"] is not None else None,
        "market": leg["market"],
        "odds": quoted.get((leg["key"], leg["side"])),
        "decimal": _clean(leg["decimal"]),
        "prob": _clean(leg["p"]),
        "prob_model": _clean(leg["p_model"]),
        "market_prob": _clean(leg["p_market"]),
        "reason": pp.reason(leg),
    }


def parlay_profiles_payload(fights, archive=None, measured=None, event_date=None):
    """The card's three parlay tickets, in the order steady, risker, risk lover.

    `fights` are the card's fights as the card exports them (pick, win_prob,
    win_prob_model, odds and odds_other); `archive` is the results frame the
    reasons are read from (r_name, b_name, date, winner, method) - only bouts
    before `event_date` - and `measured` the backtest (load_parlay_profiles),
    None when it has not been run.

    Each band is built by the rule the backtest shipped for it
    (shipped_rule), and carries that rule's measured record. A band with no
    ticket says why in a sentence rather than showing a weaker one: a card
    that cannot honestly make 50x shows no 50x ticket.
    """
    import parlay_profiles as pp
    legs, quoted, priced = _card_legs(fights, archive, event_date)
    out = []
    for band in pp.ORDER:
        profile = pp.PROFILES[band]
        rule = shipped_rule(measured, band)
        built_by = band
        if rule == band:
            ticket = pp.build(legs, band)
        else:
            # Mixed ships here; where it finds no ticket the named profile's
            # stands in - the combined procedure the backtest measures as
            # mixed_else@<band> (added after the first run, labelled so).
            ticket = pp.build(legs, "mixed", band=pp.BANDS[band])
            built_by = "mixed"
            if ticket is None:
                ticket = pp.build(legs, band)
                built_by = band
            rule = f"mixed_else@{band}"
        if rule == band:
            blurb = profile["blurb"]
        else:
            blurb = (f"Any legs the blend rates at least {pp.MIXED_MIN_P:.0%}, at least one the "
                     f"model rates above the market, until the payout reaches {profile['target']} - "
                     f"chosen at this band because it out-returned the {profile['label'].lower()} "
                     f"profile in both measured periods. Where it finds no ticket the "
                     f"{profile['label'].lower()} profile's is shown; that fallback was added after "
                     "the first backtest and its record is measured on the same cards.")
            if built_by == band:
                blurb = (f"Mixed found no {_band_text(pp.BANDS[band])} ticket on this card, so this "
                         f"is the {profile['label'].lower()} profile's: {profile['blurb'][0].lower()}"
                         f"{profile['blurb'][1:]} The record below is the combined procedure's "
                         "(mixed, else this profile), added after the first backtest.")
        if ticket is not None:
            missing = None
        elif not priced:
            missing = ("No fight on this card has both prices on file yet, so no "
                       "ticket can be built.")
        else:
            missing = (f"No combination of this card's {priced} priced "
                       f"fight{'' if priced == 1 else 's'} reaches "
                       f"{_band_text(pp.BANDS[band])} under "
                       + ("this profile." if rule == band
                          else f"the mixed rule or the {profile['label'].lower()} profile."))
        out.append({
            "profile": band,
            "rule": rule,
            "built_by": built_by,
            "label": profile["label"],
            "target": profile["target"],
            "band": list(pp.BANDS[band]),
            "blurb": blurb,
            "legs": [_leg_payload(l, quoted) for l in (ticket or {}).get("legs", [])],
            "multiplier": _clean(ticket["multiplier"]) if ticket else None,
            "prob": _clean(ticket["p"]) if ticket else None,
            "market_prob": _clean(ticket["p_market"]) if ticket else None,
            "measured": _measured_for(measured, rule),
            "missing_reason": missing,
        })
    return out


def _measured_for(measured, rule):
    """The record a ticket built by `rule` carries; None with no backtest."""
    return (None if measured is None else
            {"window": _summary(measured, "window", rule),
             "dev": _summary(measured, "dev", rule),
             "periods": measured.get("periods")})


def parlay_profiles_unbuilt(measured, error):
    """The three entries for a run whose parlay build raised: one a band, in
    the same order and shape as parlay_profiles_payload's, with no legs, no
    multiplier and the reason in a sentence - "Not built on this run
    (<ErrorType>)." `error` is the exception (or its type's name).

    THE RUN IS THE UNIT. The card still says, band by band, that this run
    built nothing, and the log records it (parlay_records' "none" rows), so
    a failure never leaves an earlier run's ticket standing as if this run
    had built it."""
    import parlay_profiles as pp
    kind = error if isinstance(error, str) else type(error).__name__
    out = []
    for band in pp.ORDER:
        profile = pp.PROFILES[band]
        rule = shipped_rule(measured, band)
        out.append({
            "profile": band, "rule": rule, "built_by": None,
            "label": profile["label"], "target": profile["target"],
            "band": list(pp.BANDS[band]), "blurb": profile["blurb"],
            "legs": [], "multiplier": None, "prob": None, "market_prob": None,
            "measured": _measured_for(measured, rule),
            "missing_reason": f"Not built on this run ({kind}).",
        })
    return out


# ---------------------------------------------------------------- method legs
#
# WHY. Tickets v2 (parlays/engine/sameday.py) take UFC method props - each
# corner's "wins by KO/TKO / submission / decision" - and no live feed prices
# them (the odds api answers the method markets with INVALID_MARKET). So each
# card fight carries, beside everything it already had and changing none of
# it, its six props as ESTIMATES: the chance as the app ships a winner (the
# corner's blended win chance) times the METHOD ESTIMATOR's share of that
# corner's wins going that way, and the estimator's price
# (engine/method_price.py, frozen in data/method_price.json) with the median
# error that price was measured to miss real props by, for its leg type and
# side. A leg that cannot be estimated keeps its place with no numbers and
# the reason.

METHOD_LEG_SOURCE = "estimated"


def method_estimator(path=None):
    """The frozen METHOD ESTIMATOR for method_legs_payload: {"model",
    "measured", "missing"}. When it cannot be used - never fitted, or a file
    whose coefficients fail their sha256 - model is None and `missing` says
    why, so every leg on the card can say it too. A dict, not an exception:
    a card without method legs is still a card."""
    try:
        import method_price as mpx
    except Exception as err:                                   # noqa: BLE001
        return {"model": None, "measured": None,
                "missing": f"The method estimator could not be loaded ({type(err).__name__})."}
    path = mpx.COEFFS if path is None else Path(path)
    try:
        model = mpx.load(path)
    except FileNotFoundError:
        return {"model": None, "measured": None,
                "missing": ("The method estimator has not been fitted "
                            "(engine/experiments/method_price_fit.py), so no prop is estimated.")}
    except mpx.FrozenMismatch:
        return {"model": None, "measured": None,
                "missing": ("The method estimator's coefficients do not match their recorded "
                            "hash, so they are not used and no prop is estimated.")}
    except Exception as err:                                   # noqa: BLE001
        return {"model": None, "measured": None,
                "missing": f"The method estimator could not be read ({type(err).__name__})."}
    return {"model": model, "measured": mpx.measured(path), "missing": None}


def _method_error_pct(measured, method_type, side):
    """The measured median error (percent of the real price) for a leg type
    and side, read from the fit script's test table; None when not on file."""
    try:
        value = measured["test"]["by_leg"][method_type][side]
    except (KeyError, TypeError):
        return None
    value = _number(value)
    return None if value is None else round(100.0 * value, 1)


def _method_moneyline(fight):
    """(the pick's no-vig moneyline chance, where it was read) for the
    method estimate, or (None, None).

    THE MEDIAN PAIR FIRST. The estimator was fitted on history's moneyline,
    one book's closing pair (method_odds.csv / odds.csv); live, the card's
    median pair across books (decimal_median / decimal_other_median, which
    predict_card.with_median_prices writes before the method legs) is the
    closest match to it - the typical book near the bell. The best pair
    takes each side's best price, often from two books: it under-counts the
    margin and leans to whichever book is generous on one side. So the
    median pair, de-vigged in proportion, when the card has both sides of
    it ("median of N books", N the thinner side's count); else the best
    pair (decimal / decimal_other: "best of books"); else the card's
    market_prob, the blend's own no-vig chance for the pick, for a fight
    carrying no pair at all ("card market chance")."""
    pairs = (("decimal_median", "decimal_other_median"), ("decimal", "decimal_other"))
    for a, b in pairs:
        pa, pb = _number(fight.get(a)), _number(fight.get(b))
        if pa is None or pb is None or pa <= 1.0 or pb <= 1.0:
            continue
        ia, ib = 1.0 / pa, 1.0 / pb
        if a == "decimal_median":
            books = _number(fight.get("books_median"))
            source = f"median of {int(books)} books" if books else "median of books"
        else:
            source = "best of books"
        return ia / (ia + ib), source
    m = _number(fight.get("market_prob"))
    return (m, "card market chance") if m is not None else (None, None)


def method_legs_payload(fight, division, archive, event_date, estimator):
    """A card fight's six method legs - for each corner, each type in
    method_price.METHOD_TYPES - as {corner, fighter, type, chance,
    market_chance, est_decimal, est_american, error_pct, source,
    moneyline_source, missing_reason}.

    The estimate's moneyline input is the card's median pair when it has
    one, else its best pair, else its market_prob (_method_moneyline says
    why); moneyline_source names which one each estimated leg was built
    from (None on a leg that was not estimated).

    fight: the card's fight (red, blue, pick, win_prob and market_prob for
    the pick, rounds_scheduled). division: the weight class FIGHT_CONTEXTS
    names for the bout. archive: the results frame (r_name, b_name, date,
    winner, method) each corner's record is read from - only bouts dated
    strictly before `event_date` (parlay_profiles.facts), as the fit's
    records were. estimator: method_estimator().

    chance is the corner's shipped win chance times the estimator's share
    of its wins by that type; market_chance the estimator's own chance of
    the prop (market only), which its price is built from; est_decimal /
    est_american that price; error_pct the median |estimate - price| / price
    measured on 2021-2024 props for the type and side ("fav": the corner's
    no-vig moneyline chance at least 0.5), in percent. Every input exists
    before the bell. No real price exists for these props live: source is
    "estimated" on every leg."""
    import method_price as mpx
    import parlay_profiles as pp
    red, blue, pick = fight.get("red"), fight.get("blue"), fight.get("pick")
    corners = (("red", red), ("blue", blue))

    def legs(reason, est=None, shipped=None, market=None):
        out = []
        for corner, name in corners:
            for method_type in mpx.METHOD_TYPES:
                e = (est or {}).get(corner, {}).get(method_type)
                dec = _clean(e["decimal"]) if e else None
                out.append({
                    "corner": corner, "fighter": name, "type": method_type,
                    "chance": _clean(shipped[corner] * e["share"]) if e else None,
                    "market_chance": _clean(e["market_chance"]) if e else None,
                    "est_decimal": dec,
                    "est_american": mpx.american(dec) if dec else None,
                    "error_pct": (_method_error_pct((estimator or {}).get("measured"), method_type,
                                                    mpx.side_of(market[corner])) if e else None),
                    "source": METHOD_LEG_SOURCE,
                    "moneyline_source": ml_source if e else None,
                    "missing_reason": None if e else reason,
                })
        return out

    model = (estimator or {}).get("model")
    p_pick = _number(fight.get("win_prob"))
    m_pick, ml_source = _method_moneyline(fight)
    if model is None:
        return legs((estimator or {}).get("missing") or "The method estimator is not loaded.")
    if not red or not blue or pick not in (red, blue) or p_pick is None:
        return legs("No shipped win chance for this fight, so no prop chance.")
    if m_pick is None or not 0.0 < m_pick < 1.0:
        return legs("No moneyline pair on file for this fight: the estimate is built from "
                    "the market's no-vig chance.")
    if not division or not str(division).strip():
        return legs("No division named for this bout (FIGHT_CONTEXTS): the estimate reads "
                    "the weight class.")
    if archive is None or not event_date:
        return legs("The fighters' UFC records could not be read on this run: the estimate "
                    "reads them.")
    red_picked = pick == red
    shipped = {"red": p_pick if red_picked else 1.0 - p_pick}
    shipped["blue"] = 1.0 - shipped["red"]
    market = {"red": m_pick if red_picked else 1.0 - m_pick}
    market["blue"] = 1.0 - market["red"]
    est = mpx.predict({"p_red": market["red"], "division": division,
                       "rounds_scheduled": fight.get("rounds_scheduled"),
                       "facts_red": pp.facts(archive, red, event_date),
                       "facts_blue": pp.facts(archive, blue, event_date)}, model)
    return legs(None, est, shipped, market)


def method_legs_unbuilt(fight, error):
    """The six legs, every one "Not estimated on this run (<ErrorType>).",
    for a run whose estimate raised: the card still says why there is no
    price, and never shows a stale one."""
    kind = error if isinstance(error, str) else type(error).__name__
    return method_legs_payload(fight, None, None, None,
                               {"model": None, "measured": None,
                                "missing": f"Not estimated on this run ({kind})."})


FINISH_SPLIT_SOURCES = {"estimator": "market-trained estimate", "model": "the model's own split"}


def finish_split_payload(fight):
    """D1-12: how a finish would arrive - {"ko", "source", "note"} - read
    from the fight's method legs (method_legs_payload) when they were
    estimated, else the model's own three-way split.

    ko is P(KO/TKO | the fight is finished). From the legs it is both
    corners' KO/TKO market chances over both corners' KO/TKO and submission
    market chances: method_price's split, which the registered test
    (experiments/finish_split_test.py) found better than the model's on
    2021-2024 finishes; from the model it is KO/TKO over KO/TKO plus
    submission of method_probs. source names which; note says why a bout
    fell back to the model (the first leg's missing_reason). None when
    neither exists."""
    legs = fight.get("method_legs") or []
    total = {"KO/TKO": 0.0, "Submission": 0.0}
    priced = [l for l in legs if l.get("type") in total and l.get("market_chance") is not None]
    if len(priced) == 4:
        for leg in priced:
            total[leg["type"]] += float(leg["market_chance"])
        both = total["KO/TKO"] + total["Submission"]
        if both > 0:
            return {"ko": _clean(total["KO/TKO"] / both), "source": FINISH_SPLIT_SOURCES["estimator"],
                    "note": None}
    probs = _method_probs(fight.get("method_probs"))
    reason = next((l.get("missing_reason") for l in legs if l.get("missing_reason")), None)
    if probs and (probs["KO/TKO"] + probs["Submission"]) > 0:
        return {"ko": _clean(probs["KO/TKO"] / (probs["KO/TKO"] + probs["Submission"])),
                "source": FINISH_SPLIT_SOURCES["model"],
                "note": reason or "The method estimator gave no split for this bout."}
    return None


def parlay_records(entries, event_name, event_date, first_start=None, timestamp=None):
    """prediction_history.json's "parlays" rows for one run of the card: ONE
    PER BAND, each leg by both full names and its corner so
    grade.grade_parlays can find the bout, at the decimal the multiplier was
    built from. Stamped in UTC: the cutoff it is graded against
    (grade.made_before_the_card) is a UTC instant.

    The run is the unit, so a band this run built no ticket for still logs a
    row - multiplier None, legs [], status "none", and the reason. It is
    never graded or counted, but as the newest row for its card and profile
    it supersedes an earlier run's ticket: a ticket the latest run before
    the bell would not have built does not stand."""
    stamp = timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = []
    for entry in entries or []:
        built = entry.get("multiplier") is not None and bool(entry.get("legs"))
        out.append({
            "event_name": event_name, "event_date": str(event_date)[:10],
            "first_start": first_start,
            "profile": entry["profile"], "rule": entry.get("rule"), "band": entry.get("band"),
            "multiplier": entry["multiplier"] if built else None,
            "prob": entry.get("prob") if built else None,
            "market_prob": entry.get("market_prob") if built else None,
            "legs": [{"red": l["red"], "blue": l["blue"], "pick": l["pick"],
                      "side": l["corner"], "market": l["market"], "decimal": l["decimal"]}
                     for l in entry["legs"]] if built else [],
            "timestamp": stamp, "status": "pending" if built else "none",
            **({} if built else {"missing_reason": entry.get("missing_reason")}),
        })
    return out


def parlay_profiles_backtest(measured):
    """The Record tab's backtest rows, read from the experiment's file: for
    each band the named profile, the rule shipped there when it differs, and
    the market-only control that says whether the model adds anything (plus
    the props variant at the long band). None when it has not been run."""
    if not measured:
        return None
    import parlay_profiles as pp
    rows = []
    for band in pp.ORDER:
        shipped = shipped_rule(measured, band)
        rules = [(band, "named")]
        if shipped != band:
            rules.append((f"mixed@{band}", "pre-registered"))
            rules.append((shipped, "shipped"))
        if band == "risk_lover":
            rules.append(("risk_lover_method", "props"))
        rules.append((f"market_only@{band}", "control"))
        for rule, role in rules:
            rows.append({"band": band, "label": pp.PROFILES[band]["label"],
                         "target": pp.PROFILES[band]["target"],
                         "rule": rule, "role": role, "shipped": rule == shipped,
                         "dev": _summary(measured, "dev", rule),
                         "window": _summary(measured, "window", rule)})
    return {"generated": measured.get("generated"),
            "protocol": measured.get("protocol"),
            "periods": measured.get("periods"),
            "cards": measured.get("cards"),
            "ship": measured.get("ship"),
            "by_snapshot": measured.get("by_snapshot"),
            "rows": rows,
            "caveats": [str(c) for c in measured.get("caveats") or []]}


def parlay_profiles_live(history, last=8):
    """The live record of the logged tickets, as grade.grade_parlays left
    them: per profile, how many settled, won, lost, were void or are still
    pending, how many cards' latest run built no ticket, the units and the
    return a ticket; and the last `last` tickets.

    Counted by grading's rule - the newest row per card and profile made
    before the card - so a re-run card counts once and a late ticket never.
    The newest row may be a "none" row (that run built nothing): it is never
    counted as a ticket, and the earlier run's ticket it supersedes is not
    counted either. A card logged under two dates is collapsed by grading
    (it marks the duplicate "superseded"), which needs the results this
    function does not have, so it reads that mark.
    """
    import parlay_profiles as pp
    from grade import is_no_ticket, made_before_the_card
    newest = {}
    for t in (history or {}).get("parlays") or []:
        if t.get("status") in ("superseded", "late") or not made_before_the_card(t):
            continue
        key = (str(t.get("event_date"))[:10], t.get("profile"))
        if key not in newest or str(t.get("timestamp") or "") > str(newest[key].get("timestamp") or ""):
            newest[key] = t
    tickets = [t for t in newest.values() if not is_no_ticket(t)]
    none = [t for t in newest.values() if is_no_ticket(t)]
    profiles = {}
    for band in pp.ORDER:
        rows = [t for t in tickets if t.get("profile") == band]
        done = [t for t in rows if t.get("status") in ("won", "lost", "void")]
        units = sum(float(t.get("profit") or 0.0) for t in done)
        profiles[band] = {
            "label": pp.PROFILES[band]["label"], "target": pp.PROFILES[band]["target"],
            "settled": len(done),
            "won": sum(t["status"] == "won" for t in done),
            "lost": sum(t["status"] == "lost" for t in done),
            "void": sum(t["status"] == "void" for t in done),
            "pending": len(rows) - len(done),
            "none": sum(t.get("profile") == band for t in none),
            "units": _clean(round(units, 4)) if done else None,
            "roi": _clean(round(units / len(done), 4)) if done else None,
        }
    order = {b: i for i, b in enumerate(pp.ORDER)}
    recent = sorted(tickets, key=lambda t: (str(t.get("event_date")), -order.get(t.get("profile"), 9)),
                    reverse=True)[:last]
    return {
        "profiles": profiles,
        "last": [{"event_name": t.get("event_name"), "event_date": t.get("event_date"),
                  "profile": t.get("profile"), "rule": t.get("rule"),
                  "multiplier": _clean(t.get("multiplier")), "prob": _clean(t.get("prob")),
                  "status": t.get("status"), "profit": _clean(t.get("profit")),
                  "legs": [{"pick": l.get("pick"), "decimal": _clean(l.get("decimal")),
                            "outcome": l.get("outcome")} for l in t.get("legs") or []]}
                 for t in recent],
    }


def fighters_payload(final_stats, columns=None):
    """Every fighter's current career state, for search and head-to-head.

    Keyed by fighter id with a name lookup beside it, because the app resolves
    a typed name to an id exactly once and then works in ids - two fighters
    genuinely share the name Bruno Silva in this dataset.

    COLUMNAR, because this is the one payload big enough to care. Repeating
    thirty-three key names across 2,617 fighters costs more bytes than the
    numbers do - it was 2.1 MB as objects and is about a third of that as
    parallel arrays. The app rebuilds the object for the one or two fighters
    it is actually showing.
    """
    frame = final_stats if columns is None else final_stats[list(columns)]
    names = list(frame.columns)
    ids = [str(i) for i in frame.index]
    values = [[_clean(v) for v in row] for row in frame.to_numpy()]
    return {
        "schema": SCHEMA_VERSION,
        "generated": _now(),
        "count": len(ids),
        "columns": names,
        "ids": ids,
        "values": values,
    }


def names_payload(name_by_id):
    """id -> display name, and the search index the app types against."""
    return {
        "schema": SCHEMA_VERSION,
        "generated": _now(),
        "names": {str(k): str(v) for k, v in name_by_id.items()},
    }


def by_event(history, limit=10):
    """Graded picks per card, newest first: [{date, event, graded, correct,
    void, bouts}]. bouts lists each pick as {red, blue, pick, result}
    (won / lost / void) so the Card tab can tag its bouts; a void pick is one
    whose bout was not graded (a no contest, a cancelled fight) and never
    counts in graded or correct.

    Counted by grade.py's own rules, so the cards add up to its unique-bout
    record: picks logged after their card never count, a bout is its most
    recent pick, and a bout logged twice (a card renamed and re-logged) is one
    bout - matched as grade.py matches, the same two fighters within its date
    tolerance (an Australian card is logged a day apart, sometimes across a
    month end). Keyed by the card's date, not its name.
    """
    from collections import Counter
    from grade import DATE_TOLERANCE, deduplicate
    from name_resolution import norm_name

    def day(pick):
        try:
            return datetime.strptime(str(pick.get("event_date"))[:10], "%Y-%m-%d")
        except ValueError:
            return None

    kept = []          # [(pair, day, pick)]
    for pick in deduplicate((history or {}).get("predictions", [])):
        if pick.get("status") not in ("correct", "incorrect") or day(pick) is None:
            continue
        pair = tuple(sorted((norm_name(pick.get("red_corner")), norm_name(pick.get("blue_corner")))))
        twin = next((i for i, (p, d, _) in enumerate(kept)
                     if p == pair and abs(d - day(pick)) <= DATE_TOLERANCE), None)
        if twin is None:
            kept.append((pair, day(pick), pick))
        elif str(pick.get("timestamp") or "") > str(kept[twin][2].get("timestamp") or ""):
            kept[twin] = (pair, day(pick), pick)
    # Void picks of a bout not graded under another log entry, one per bout.
    voids = []
    for pick in deduplicate((history or {}).get("predictions", [])):
        if pick.get("status") != "void" or day(pick) is None:
            continue
        pair = tuple(sorted((norm_name(pick.get("red_corner")), norm_name(pick.get("blue_corner")))))
        if any(p == pair and abs(d - day(pick)) <= DATE_TOLERANCE for p, d, _ in kept + voids):
            continue
        voids.append((pair, day(pick), pick))
    word = {"correct": "won", "incorrect": "lost", "void": "void"}
    cards = {}
    for _, _, pick in kept + voids:
        card = cards.setdefault(str(pick.get("event_date") or "")[:10],
                                {"names": Counter(), "graded": 0, "correct": 0, "void": 0, "bouts": []})
        graded = pick["status"] != "void"
        if graded:
            card["names"][pick.get("event_name") or ""] += 1
        card["graded"] += graded
        card["correct"] += pick["status"] == "correct"
        card["void"] += not graded
        card["bouts"].append({"red": pick.get("red_corner"), "blue": pick.get("blue_corner"),
                              "pick": pick.get("predicted_winner"), "result": word[pick["status"]]})
    rows = [{"date": date, "event": (card["names"] or Counter({"": 1})).most_common(1)[0][0],
             "graded": card["graded"], "correct": card["correct"], "void": card["void"], "bouts": card["bouts"]}
            for date, card in cards.items() if date and card["graded"]]
    return sorted(rows, key=lambda r: r["date"], reverse=True)[:limit]


def upcoming(history, today=None):
    """Bouts picked and still to be fought: pending picks dated today or
    later, one per bout. "Pending" alone also counts picks whose fight never
    happened (a withdrawal, a renamed card), which will never be graded."""
    from name_resolution import norm_name
    today = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    bouts = {tuple(sorted((norm_name(p.get("red_corner")), norm_name(p.get("blue_corner")))))
             for p in (history or {}).get("predictions", [])
             if p.get("status") == "pending" and str(p.get("event_date") or "")[:10] >= today}
    return len(bouts)


def _clean_tree(value):
    """_clean over every number in nested dicts and lists; a count stays an
    integer."""
    if isinstance(value, dict):
        return {str(k): _clean_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_tree(v) for v in value]
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return _clean(value)


def by_engine(summary):
    """The live record per engine version with the market beside it, as
    grade.py wrote it into the history's summary (grade.engine_record): one
    row per bout, the market's own price on the same bouts, the difference
    with its 95% interval, and segments under 100 bouts flagged. Read, never
    recomputed here, so the app shows what grading measured. Missing - a
    log not yet graded by a grade.py that splits by version - it says so."""
    record = (summary or {}).get("by_engine")
    if not record:
        return {"versions": [], "reason": "the log has not been graded since grading "
                                          "began splitting the record by engine version"}
    return _clean_tree(record)


def expected_range(history, today=None):
    """G1-20: this year's graded bouts logged by the engine shown now (one
    per bout, as the record counts them) against the range their chances
    expected (shared/expected_range.py). The year and the engine's start
    say what the count covers; the replay's UFC line rides with it."""
    import sys
    shared = str(Path(__file__).resolve().parents[1] / "shared")
    if shared not in sys.path:
        sys.path.insert(0, shared)
    import expected_range as er
    from grade import ENGINE_VERSIONS, engine_version
    from ufc_miss_audit import bouts
    year = (today or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:4]
    current = ENGINE_VERSIONS[-1]
    since = max(f"{year}-01-01", current["from"] or "")
    picks = [p for _, _, p in bouts(history)
             if str(p.get("event_date"))[:4] == year and engine_version(p) == current["key"]]
    return er.block([(p.get("win_probability"), p["status"] == "correct") for p in picks],
                    f"since {since} ({current['label'].lower()}, the engine shown now)", replay=er.replay("UFC"))


# The quick view's "high confidence" (the owner's): a pick the model gives
# this chance or more. Not a measured band - the card's bet labels are not
# shown for that reason - so its own record rides with it.
HIGH_CONFIDENCE = 0.65


def high_confidence(history, at_least=HIGH_CONFIDENCE):
    """The engine shown now's graded picks at `at_least` or more, one per
    bout as the record counts them: {at_least, bouts, right, scope}."""
    from grade import ENGINE_VERSIONS, SMALL_SAMPLE, engine_version
    from ufc_miss_audit import bouts
    current = ENGINE_VERSIONS[-1]
    picks = [p for _, _, p in bouts(history)
             if engine_version(p) == current["key"] and p.get("win_probability") is not None
             and float(p["win_probability"]) >= at_least]
    return {"at_least": at_least, "bouts": len(picks),
            "right": sum(p["status"] == "correct" for p in picks),
            "small_sample": len(picks) < SMALL_SAMPLE,
            "scope": f"since {current['from']} ({current['label'].lower()}, the engine shown now)"}


def upset_record():
    """The quick bar's Upsets filter's past record for the UFC: the
    pre-registered experiments/upset_record_test.py's line, read through
    shared/upset_record.py (its shape is there) - never typed here."""
    import sys
    shared = str(Path(__file__).resolve().parents[1] / "shared")
    if shared not in sys.path:
        sys.path.insert(0, shared)
    import upset_record as ur
    return ur.record("UFC")


def performance_payload(history, auc_by_year=None, backtest=None,
                        strategies=None):
    """The track record and what the strategies actually returned.

    The confirm-period figures are the ones that mean anything and the payload
    says so, because the tune-period +6.1% is exactly the number that would
    otherwise get screenshotted.

    THE LIVE ACCURACY POOLS EVERY ENGINE VERSION, and the first of them could
    see each fighter's final career record. by_engine splits it, with the
    market's own price on the same bouts beside each version; void rows -
    picks that can never be graded - are counted with their reasons, not left
    to read as still to come.
    """
    summary = (history or {}).get("summary", {})
    graded = summary.get("graded") or 0
    return {
        "schema": SCHEMA_VERSION,
        "generated": _now(),
        # TWO DIFFERENT DENOMINATORS, and conflating them put 59.3% on a tile
        # whose own sub-label read "128 of 204", which is 62.7%. The stored
        # accuracy is over UNIQUE BOUTS; correct/graded counts a bout once per
        # time it was predicted, so a card predicted three times counts thrice.
        # The unique figure is the honest one and the label now says so.
        "track_record": {
            "predictions": summary.get("total"),
            "graded": graded,
            "correct": summary.get("correct"),
            "pending": summary.get("pending"),
            "unique_bouts": summary.get("unique_bouts_graded"),
            "accuracy": _clean(summary.get("accuracy")),
            "accuracy_basis": "unique bouts",
            "accuracy_scope": "every engine version pooled; see by_engine",
            "void": summary.get("void"),
            "void_reasons": summary.get("void_reasons"),
            "by_engine": by_engine(summary),
            "by_event": by_event(history),
            # G1-17 / D1-13: the live method and finish log loss (grade.method_live).
            "method_live": summary.get("method_live"),
            # F1-10: when the graded prices were seen, against the first bout.
            "near_close": summary.get("near_close"),
            # G1-20: this year's count right against the range its chances expected.
            "expected_range": expected_range(history),
            "high_confidence": high_confidence(history),
            # The Upsets filter's past record (+150 or longer, our chance 30% or more).
            "upset_record": upset_record(),
            "upcoming": upcoming(history),
        },
        "auc_by_year": auc_by_year or [],
        "roi_by_year": backtest or [],
        "strategies": strategies or [],
        "notes": {
            "which_number_counts":
                "The confirm period is 2020 onward. Anything before it was "
                "used to choose how the strategies work, so its +6.1% is not "
                "a forecast. The confirm number is.",
            "leak":
                "Figures published before 2026-09-18 came from a model that "
                "could see each fighter's final career record, which inflated "
                "historical accuracy to 78% and backtests to +16.2%. Those "
                "numbers were fiction and are not shown here.",
            "market":
                "The benchmark is the market's own price, and it is hard to "
                "beat. Each engine version's record is shown beside the "
                "market's on the same bouts, with an interval on the "
                "difference; where that interval spans zero, the picks have "
                "not been shown to beat the market, and a segment flagged as "
                "a small sample is too small to say either way.",
        },
    }


# Files big enough that pretty-printing costs real mobile data. They are
# rewritten wholesale on every sync anyway, so a readable diff buys nothing.
COMPACT = {"fighters", "names"}


def write_all(directory, payloads):
    """Write each payload to <directory>/<name>.json, creating the directory.

    Sorted keys and a trailing newline so a regenerated file that changed
    nothing produces an empty diff, which is what keeps the daily commit
    readable.

    allow_nan=False is the load-bearing argument: Python writes a bare NaN by
    default, which is not valid JSON, and JSON.parse throws on it. That is a
    blank screen on a phone rather than an error anyone can read.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, payload in payloads.items():
        path = directory / f"{name}.json"
        if name in COMPACT:
            text = json.dumps(payload, sort_keys=True, allow_nan=False,
                              separators=(",", ":"))
        else:
            text = json.dumps(payload, indent=1, sort_keys=True,
                              allow_nan=False)
        path.write_text(text + "\n")
        written.append(path)
    return written


# Constants the app's JavaScript needs to reproduce the matchup advantages.
# EXPORTED RATHER THAN COPIED. A hand-transcribed constant in a second language
# is a silent divergence waiting to happen - the app would keep computing a
# striking advantage with last year's league baseline and nothing would say so.
# tests/test_app_export.py checks this list against the module itself.
MATCHUP_CONSTANTS = (
    "LEAGUE_SIG_LANDED_PER_MIN", "LEAGUE_SIG_ACC", "LEAGUE_SIG_ATT_PER_MIN",
    "LEAGUE_TD_ATT_PER_MIN", "LEAGUE_TD_ACC", "LEAGUE_CTRL_SEC_PER_MIN",
    "LEAGUE_SUB_ATT_PER_MIN", "LEAGUE_KD_PER_MIN",
    "LEAGUE_HEAD_ABSORBED_PER_MIN",
    "RATE_RATIO_FLOOR", "RATE_RATIO_CAP", "PROBABILITY_EPS",
    "K_STRIKE_VOLUME_MIN", "K_STRIKE_ABSORBED_MIN", "K_TD_RATE_MIN",
    "K_TD_CONCEDED_MIN", "K_CTRL_MIN", "K_CTRL_CONCEDED_MIN",
    "K_SUB_ATT_MIN", "K_SUB_CONCEDED_MIN",
    "K_SIG_ACC_ATT", "K_SIG_DEF_ATT", "K_TD_ACC_ATT", "K_TD_DEF_ATT",
    "STRIKE_ADV_SD", "TD_ADV_SD", "CTRL_ADV_SD", "SUB_ADV_SD",
    "GRAP_W_CTRL", "GRAP_W_SUB", "GRAP_W_TD",
    "SIZE_W_HEIGHT", "SIZE_W_REACH", "SIZE_W_APE",
    "HEIGHT_DIFF_SD_CM", "REACH_DIFF_SD_CM", "WEIGHT_DIFF_SD_KG",
    "HEIGHT_MIN_CM", "HEIGHT_MAX_CM", "REACH_MIN_CM", "REACH_MAX_CM",
)


def constants_payload(matchup_module):
    """Every constant the app needs, read straight off the module."""
    values = {}
    missing = []
    for name in MATCHUP_CONSTANTS:
        if not hasattr(matchup_module, name):
            missing.append(name)
            continue
        # NOT rounded. _clean trims a fighter's stats to six decimals to save
        # mobile data, which is far inside their measurement error - but a
        # CONSTANT is used as an exact divisor, and rounding
        # LEAGUE_SIG_ATT_PER_MIN (a derived 7.8730761...) moved the app's
        # striking advantage in the ninth decimal place against Python's.
        value = getattr(matchup_module, name)
        values[name] = None if value != value else float(value)
    if missing:
        raise AttributeError(
            "matchup.py is missing constants the app expects: "
            + ", ".join(missing))
    return {"schema": SCHEMA_VERSION, "generated": _now(),
            "matchup": values}
