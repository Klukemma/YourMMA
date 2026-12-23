"""The upsets filter's past record, for each app's data.

The filter (shared/desk.js, the quick bar's "Upsets") shows a side the
market prices at decimal 2.5 or more (+150) at the best price on file and
the app's own chance gives 0.3 or more (soccer: home or away, never the
draw). How such sides did over past seasons the apps did not log is the
pre-registered engine/experiments/upset_record_test.py; record(sport) is
that sport's line, read from its result and never typed by hand:

    {"min_decimal": 2.5, "min_chance": 0.3, "scope": seasons and the price used,
     "picks": n, "won": n, "mean_chance": x, "market_chance": x,
     "roi": x, "roi_lo": x, "roi_hi": x, "sentence": one sentence built from them}

A number that is missing is None, with "reason" saying why: the test has
not run, or the sport had too few past picks to measure a return. The
return always comes with its interval, and the sentence always ends with
MARKET.
"""
import json
from pathlib import Path

RESULT = Path(__file__).resolve().parents[1] / "engine" / "experiments" / "upset_record_test.json"
SPORTS = ("NFL", "UFC", "soccer")
KEYS = ("min_decimal", "min_chance", "scope", "picks", "won", "mean_chance", "market_chance", "roi", "roi_lo",
        "roi_hi", "sentence")
NOT_RUN = "the past record has not been measured yet (engine/experiments/upset_record_test.py)"
MARKET = "The market is hard to beat."
NOUN = {"NFL": "NFL underdogs", "UFC": "UFC underdogs", "soccer": "home or away underdogs"}
PRICE = {"NFL": "the closing price", "UFC": "the closing price", "soccer": "the average closing price"}


def price_words(sport, min_decimal):
    """The price floor as the app shows it: American odds for the NFL and
    MMA, decimal for soccer."""
    if sport == "soccer":
        return f"{min_decimal:.2f} or more"
    return f"+{round((min_decimal - 1) * 100)} or longer"


def reading(lo, hi):
    """The return's interval in words: the plan's three readings."""
    if hi < 0:
        return "a loss beyond chance"
    if lo > 0:
        return "a profit beyond chance over those seasons, which is not a promise for the next"
    return "no profit or loss shown beyond chance"


def pct(x, sign=False):
    return f"{x * 100:+.1f}%" if sign else f"{x * 100:.1f}%"


def sentence(sport, r, min_decimal, min_chance):
    """One plain sentence from the numbers of r (a by_sport block)."""
    return (f"In {r['seasons']}, {r['picks']:,} {NOUN[sport]} at {price_words(sport, min_decimal)} that our "
            f"chances gave {min_chance * 100:.0f}% or more won {r['won']:,} ({pct(r['won'] / r['picks'])}); we "
            f"gave them {pct(r['mean_chance'])} on average and the market {pct(r['market_chance'])}. One unit on "
            f"each at {PRICE[sport]} returned {pct(r['roi'], True)} (95% interval {pct(r['roi_lo'], True)} to "
            f"{pct(r['roi_hi'], True)}): {reading(r['roi_lo'], r['roi_hi'])}. {MARKET}")


def _r(x):
    return None if x is None else round(float(x), 4)


def record(sport, path=RESULT):
    """The sport's line, in the shape above."""
    try:
        data = json.loads(Path(path).read_text())
        body = data["body"]
        d, r = body["definition"], body["by_sport"][sport]
    except (OSError, ValueError, KeyError, TypeError):
        return dict({k: None for k in KEYS}, reason=NOT_RUN)
    out = {"min_decimal": d["min_decimal"], "min_chance": d["min_chance"], "scope": r["scope"],
           "picks": r["picks"], "won": r.get("won")}
    if r.get("reason") or not r.get("picks"):
        out.update({k: None for k in KEYS if k not in out})
        out["reason"] = r.get("reason") or "no past pick passed the filter"
        return out
    out.update({k: _r(r[k]) for k in ("mean_chance", "market_chance", "roi", "roi_lo", "roi_hi")})
    out["sentence"] = sentence(sport, r, d["min_decimal"], d["min_chance"])
    return out
